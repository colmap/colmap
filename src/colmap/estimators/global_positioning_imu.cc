// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/global_positioning_imu.h"

#include "colmap/estimators/cost_functions/manifold.h"
#include "colmap/geometry/sim3.h"
#include "colmap/inertial/preintegration_cost.h"
#include "colmap/util/logging.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <memory>
#include <utility>
#include <vector>

#include <ceres/ceres.h>

namespace colmap {
namespace {

// Zero-mean prior on the accelerometer bias of a 9-D IMU state.
struct AccelBiasPriorCostFunctor {
  explicit AccelBiasPriorCostFunctor(double stddev) : inv_stddev_(1 / stddev) {}

  static ceres::CostFunction* Create(double stddev) {
    return new ceres::AutoDiffCostFunction<AccelBiasPriorCostFunctor, 3, 9>(
        new AccelBiasPriorCostFunctor(stddev));
  }

  template <typename T>
  bool operator()(const T* const imu_state, T* residuals) const {
    for (int i = 0; i < 3; ++i) {
      residuals[i] = imu_state[6 + i] * T(inv_stddev_);
    }
    return true;
  }

 private:
  const double inv_stddev_;
};

// An IMU edge between two frames positioned by global positioning.
struct EdgeGeometry {
  const ImuEdge* edge = nullptr;
  // Metric pose of the IMU on the rig (frame centers are rig origins).
  Rigid3d imu_from_rig;
  Eigen::Quaterniond rig1_from_world;
  Eigen::Quaterniond rig2_from_world;
};

std::vector<EdgeGeometry> CollectEdgeGeometry(
    const std::vector<RigImuEdges>& rig_imu_edges,
    const Reconstruction& reconstruction,
    GlobalPositioner& positioner,
    size_t* num_edges) {
  std::vector<EdgeGeometry> geometries;
  size_t num_inactive = 0;
  size_t num_invalid = 0;
  *num_edges = 0;
  for (const RigImuEdges& rig_edges : rig_imu_edges) {
    for (const ImuEdge& edge : rig_edges.edges) {
      ++*num_edges;
      if (edge.frame_id1 == edge.frame_id2 ||
          !reconstruction.ExistsFrame(edge.frame_id1) ||
          !reconstruction.ExistsFrame(edge.frame_id2) ||
          positioner.FrameCenterParameterBlock(edge.frame_id1) == nullptr ||
          positioner.FrameCenterParameterBlock(edge.frame_id2) == nullptr) {
        ++num_inactive;
        continue;
      }
      const PreintegratedImuData& data = edge.data;
      if (!(data.delta_t > 0) || !data.covariance.allFinite() ||
          data.sqrt_info.isZero()) {
        ++num_invalid;
        continue;
      }
      EdgeGeometry& geometry = geometries.emplace_back();
      geometry.edge = &edge;
      geometry.imu_from_rig = rig_edges.imu_from_rig;
      geometry.rig1_from_world =
          reconstruction.Frame(edge.frame_id1).RigFromWorld().rotation();
      geometry.rig2_from_world =
          reconstruction.Frame(edge.frame_id2).RigFromWorld().rotation();
    }
  }
  if (num_inactive > 0 || num_invalid > 0) {
    LOG(INFO) << "Skipped " << num_inactive
              << " IMU edges outside the positioned frames and " << num_invalid
              << " invalid ones";
  }
  return geometries;
}

struct InertialInitialization {
  double scale = 1;
  Eigen::Vector3d gravity_direction = Eigen::Vector3d::Zero();
  // In the units of the frame centers.
  std::unordered_map<frame_t, Eigen::Vector3d> velocities;
};

// Composes chains of consecutive edges into windows of at least
// `window_duration` seconds (a shorter remainder of at least half of it is
// kept). Edges whose biases differ start a new window.
std::vector<EdgeGeometry> ComposeWindows(
    const std::vector<EdgeGeometry>& geometries,
    double window_duration,
    std::deque<ImuEdge>* composed) {
  std::vector<EdgeGeometry> windows;
  size_t i = 0;
  while (i < geometries.size()) {
    EdgeGeometry window = geometries[i];
    ImuEdge edge;
    edge.frame_id1 = window.edge->frame_id1;
    edge.frame_id2 = window.edge->frame_id2;
    edge.data = window.edge->data;
    size_t j = i + 1;
    while (edge.data.delta_t < window_duration && j < geometries.size() &&
           geometries[j].edge->frame_id1 == edge.frame_id2 &&
           geometries[j].edge->data.biases == edge.data.biases) {
      edge.data =
          ComposePreintegratedImuData(edge.data, geometries[j].edge->data);
      edge.frame_id2 = geometries[j].edge->frame_id2;
      window.rig2_from_world = geometries[j].rig2_from_world;
      ++j;
    }
    if (edge.data.delta_t >= 0.5 * window_duration) {
      window.edge = &composed->emplace_back(std::move(edge));
      windows.push_back(window);
    }
    i = j;
  }
  return windows;
}

// Inertial-only solve at fixed frame poses with the full IMU residuals and the
// biases held at their linearization point. Unknowns: the velocities and, if
// not `fix_scale_and_gravity`, the scale and the gravity direction. With
// `robust`, a Cauchy loss at the median residual norm of the start values
// keeps the fit to the bulk of the edges.
bool SolveInertialAtFixedPoses(
    const std::vector<EdgeGeometry>& geometries,
    const std::unordered_map<frame_t, Eigen::Vector3d>& frame_centers,
    bool fix_scale_and_gravity,
    bool robust,
    double* log_scale,
    Eigen::Vector3d* gravity_direction,
    std::unordered_map<frame_t, Eigen::Vector3d>* velocities,
    ceres::Solver::Summary* summary,
    double* loss_scale) {
  using Pose = Eigen::Matrix<double, 7, 1>;
  const auto to_pose = [](const Eigen::Quaterniond& rotation,
                          const Eigen::Vector3d& translation) {
    Pose pose;
    pose << rotation.coeffs(), translation;
    return pose;
  };

  // Node-based containers, as Ceres keeps pointers to the values.
  std::unordered_map<frame_t, Pose> rigs_from_world;
  std::unordered_map<frame_t, ImuState> imu_states;
  std::deque<Pose> imus_from_rig;
  std::vector<std::unique_ptr<ceres::CostFunction>> cost_functions;
  std::vector<std::array<double*, 7>> parameters;
  std::vector<double> residual_norms;
  for (const EdgeGeometry& geometry : geometries) {
    const PreintegratedImuData& data = geometry.edge->data;
    const frame_t frame_id1 = geometry.edge->frame_id1;
    const frame_t frame_id2 = geometry.edge->frame_id2;
    rigs_from_world[frame_id1] =
        to_pose(geometry.rig1_from_world,
                -(geometry.rig1_from_world * frame_centers.at(frame_id1)));
    rigs_from_world[frame_id2] =
        to_pose(geometry.rig2_from_world,
                -(geometry.rig2_from_world * frame_centers.at(frame_id2)));
    for (const frame_t frame_id : {frame_id1, frame_id2}) {
      auto [it, inserted] = imu_states.try_emplace(frame_id);
      if (inserted) {
        it->second.velocity() = velocities->at(frame_id);
        it->second.bias_gyro() = data.biases.head<3>();
        it->second.bias_accel() = data.biases.tail<3>();
      }
    }
    Pose& imu_from_rig = imus_from_rig.emplace_back(to_pose(
        geometry.imu_from_rig.rotation(), geometry.imu_from_rig.translation()));
    cost_functions.push_back(
        std::make_unique<AnalyticalVisualCentricImuPreintegrationCostFunction>(
            &data, /*imu_from_cam_is_metric=*/true));
    parameters.push_back({log_scale,
                          gravity_direction->data(),
                          imu_from_rig.data(),
                          rigs_from_world.at(frame_id1).data(),
                          imu_states.at(frame_id1).params.data(),
                          rigs_from_world.at(frame_id2).data(),
                          imu_states.at(frame_id2).params.data()});
  }
  for (size_t i = 0; i < cost_functions.size(); ++i) {
    Eigen::Matrix<double, 15, 1> residuals;
    if (cost_functions[i]->Evaluate(
            parameters[i].data(), residuals.data(), nullptr) &&
        residuals.allFinite()) {
      residual_norms.push_back(residuals.norm());
    }
  }
  if (residual_norms.empty()) {
    return false;
  }
  std::nth_element(residual_norms.begin(),
                   residual_norms.begin() + residual_norms.size() / 2,
                   residual_norms.end());
  *loss_scale = std::max(residual_norms[residual_norms.size() / 2], 1e-6);

  ceres::CauchyLoss loss(*loss_scale);
  ceres::Problem::Options problem_options;
  problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
  ceres::Problem problem(problem_options);
  for (size_t i = 0; i < cost_functions.size(); ++i) {
    double* const* block = parameters[i].data();
    problem.AddResidualBlock(cost_functions[i].release(),
                             robust ? &loss : nullptr,
                             std::vector<double*>(block, block + 7));
    for (const int k : {2, 3, 5}) {
      problem.SetParameterBlockConstant(block[k]);
    }
  }
  if (fix_scale_and_gravity) {
    problem.SetParameterBlockConstant(log_scale);
    problem.SetParameterBlockConstant(gravity_direction->data());
  } else {
    SetManifold(&problem, gravity_direction->data(), CreateSphereManifold<3>());
  }
  for (auto& [_, imu_state] : imu_states) {
    SetManifold(&problem,
                imu_state.params.data(),
                CreateSubsetManifold(9, {3, 4, 5, 6, 7, 8}));
  }

  ceres::Solver::Options solver_options;
  solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  solver_options.max_num_iterations = 100;
  solver_options.logging_type = ceres::SILENT;
  ceres::Solve(solver_options, &problem, summary);
  if (!summary->IsSolutionUsable() || !std::isfinite(*log_scale)) {
    return false;
  }
  for (const auto& [frame_id, imu_state] : imu_states) {
    (*velocities)[frame_id] = imu_state.velocity();
  }
  return true;
}

// Inertial initialization at the fixed vision-only frame poses, started from
// unit scale, velocities from finite differences of the frame centers, and the
// gravity direction opposite to the summed velocity changes. The biases stay
// at their linearization point.
//
// The scale and gravity direction are fitted over windows of composed edges
// (`window_duration`): between consecutive frames, the displacement can be as
// small as the noise of the vision-only centers, and a fit to such edges
// underestimates the scale, down to zero (EuRoC MH_01). A Cauchy loss guards
// against misplaced frames (also MH_01: one frame with a single observation,
// 200 m off). The velocities of all frames are then fitted at the fixed scale
// and gravity direction.
bool InitializeInertial(
    const std::vector<EdgeGeometry>& geometries,
    const std::unordered_map<frame_t, Eigen::Vector3d>& frame_centers,
    double window_duration,
    InertialInitialization* init) {
  std::unordered_map<frame_t, Eigen::Vector3d> velocities;
  std::unordered_map<frame_t, int> num_velocities;
  Eigen::Vector3d sum_delta_v = Eigen::Vector3d::Zero();
  for (const EdgeGeometry& geometry : geometries) {
    const PreintegratedImuData& data = geometry.edge->data;
    const frame_t frame_id1 = geometry.edge->frame_id1;
    const frame_t frame_id2 = geometry.edge->frame_id2;
    const Eigen::Vector3d velocity =
        (frame_centers.at(frame_id2) - frame_centers.at(frame_id1)) /
        data.delta_t;
    for (const frame_t frame_id : {frame_id1, frame_id2}) {
      auto [it, inserted] =
          velocities.try_emplace(frame_id, Eigen::Vector3d::Zero());
      it->second += velocity;
      ++num_velocities[frame_id];
    }
    sum_delta_v +=
        geometry.rig1_from_world.conjugate() *
        (geometry.imu_from_rig.rotation().conjugate() * data.delta_v);
  }
  for (auto& [frame_id, velocity] : velocities) {
    velocity /= num_velocities.at(frame_id);
  }

  // v_end - v_start = g * T + sum_ij R_i * delta_v_ij, and the change of
  // velocity is small compared to g * T.
  Eigen::Vector3d gravity_direction = -sum_delta_v.normalized();
  double log_scale = 0;

  std::deque<ImuEdge> composed;
  std::vector<EdgeGeometry> windows;
  if (window_duration > 0) {
    windows = ComposeWindows(geometries, window_duration, &composed);
  }
  const bool use_windows = windows.size() >= 3;
  ceres::Solver::Summary summary;
  double loss_scale = 0;
  if (!SolveInertialAtFixedPoses(use_windows ? windows : geometries,
                                 frame_centers,
                                 /*fix_scale_and_gravity=*/false,
                                 /*robust=*/true,
                                 &log_scale,
                                 &gravity_direction,
                                 &velocities,
                                 &summary,
                                 &loss_scale)) {
    return false;
  }
  const double scale = std::exp(log_scale);
  LOG(INFO) << "Inertial initialization: scale " << scale << " from "
            << (use_windows ? windows.size() : geometries.size())
            << (use_windows ? " windows" : " edges") << ", loss scale "
            << loss_scale << ", cost " << summary.initial_cost << " -> "
            << summary.final_cost << " in " << summary.iterations.size()
            << " iterations ("
            << ceres::TerminationTypeToString(summary.termination_type) << ")";
  if (!std::isfinite(scale) || !(scale > 0)) {
    return false;
  }
  if (use_windows && !SolveInertialAtFixedPoses(geometries,
                                                frame_centers,
                                                /*fix_scale_and_gravity=*/true,
                                                /*robust=*/true,
                                                &log_scale,
                                                &gravity_direction,
                                                &velocities,
                                                &summary,
                                                &loss_scale)) {
    return false;
  }

  init->scale = scale;
  init->gravity_direction = gravity_direction;
  init->velocities = std::move(velocities);
  return true;
}

// RMS of the metric position residuals of the edges.
double PositionRMSE(const std::vector<EdgeGeometry>& geometries,
                    const std::unordered_map<frame_t, Eigen::Vector3d>& centers,
                    const std::unordered_map<frame_t, ImuState>& imu_states,
                    double log_scale,
                    const Eigen::Vector3d& gravity_direction) {
  if (geometries.empty()) {
    return -1;
  }
  double sum_squared = 0;
  const double scale = std::exp(log_scale);
  for (const EdgeGeometry& geometry : geometries) {
    const PreintegratedImuData& data = geometry.edge->data;
    const frame_t frame_id1 = geometry.edge->frame_id1;
    const frame_t frame_id2 = geometry.edge->frame_id2;
    const Rigid3d rig_from_imu = Inverse(geometry.imu_from_rig);
    const Eigen::Quaterniond world_from_rig1 =
        geometry.rig1_from_world.conjugate();
    const Eigen::Quaterniond world_from_rig2 =
        geometry.rig2_from_world.conjugate();
    const Eigen::Vector3d p1 = scale * centers.at(frame_id1) +
                               world_from_rig1 * rig_from_imu.translation();
    const Eigen::Vector3d p2 = scale * centers.at(frame_id2) +
                               world_from_rig2 * rig_from_imu.translation();
    const ImuState& state1 = imu_states.at(frame_id1);
    const ImuState& state2 = imu_states.at(frame_id2);
    Eigen::Vector3d position_residual;
    Eigen::Vector3d velocity_residual;
    ComputeInertialPositionVelocityResiduals<double>(
        data,
        world_from_rig1 * rig_from_imu.rotation(),
        p1,
        p2,
        scale * state1.velocity(),
        scale * state2.velocity(),
        gravity_direction * data.gravity_magnitude,
        state1.params.data(),
        state2.params.data(),
        position_residual.data(),
        velocity_residual.data());
    sum_squared += position_residual.squaredNorm();
  }
  return std::sqrt(sum_squared / geometries.size());
}

// Positions the frames on IMU edges that global positioning left out because
// they have no observations, whose centers are otherwise arbitrary: propagates
// position and velocity along the edges from the positioned neighbors, forward
// in time, then backward for frames before the first positioned one. Returns
// the number of frames positioned.
size_t PropagateUnobservedFrames(
    const std::vector<RigImuEdges>& rig_imu_edges,
    double scale,
    const Eigen::Vector3d& gravity_direction,
    Reconstruction& reconstruction,
    std::unordered_map<frame_t, ImuState>& imu_states) {
  size_t num_propagated = 0;
  const auto propagate = [&](const RigImuEdges& rig_edges,
                             const ImuEdge& edge,
                             bool forward) {
    const frame_t known_id = forward ? edge.frame_id1 : edge.frame_id2;
    const frame_t unknown_id = forward ? edge.frame_id2 : edge.frame_id1;
    const PreintegratedImuData& data = edge.data;
    if (imu_states.count(known_id) == 0 || imu_states.count(unknown_id) > 0 ||
        !reconstruction.ExistsFrame(unknown_id) ||
        !reconstruction.Frame(unknown_id).HasPose() || !(data.delta_t > 0) ||
        !data.covariance.allFinite()) {
      return;
    }
    // Metric positions and velocities of the IMU in the world frame.
    const Rigid3d rig_from_imu = Inverse(rig_edges.imu_from_rig);
    const Rigid3d& known_from_world =
        reconstruction.Frame(known_id).RigFromWorld();
    Rigid3d& unknown_from_world =
        reconstruction.Frame(unknown_id).RigFromWorld();
    const Eigen::Quaterniond world_from_known =
        known_from_world.rotation().conjugate();
    const Eigen::Quaterniond world_from_unknown =
        unknown_from_world.rotation().conjugate();
    const Eigen::Quaterniond world_from_imu1 =
        (forward ? world_from_known : world_from_unknown) *
        rig_from_imu.rotation();
    const double dt = data.delta_t;
    const Eigen::Vector3d gravity = gravity_direction * data.gravity_magnitude;
    const Eigen::Vector3d delta_v =
        gravity * dt + world_from_imu1 * data.delta_v;
    const Eigen::Vector3d delta_p =
        0.5 * gravity * dt * dt + world_from_imu1 * data.delta_p;
    const ImuState& known_state = imu_states.at(known_id);
    const Eigen::Vector3d known_position =
        scale * known_from_world.TgtOriginInSrc() +
        world_from_known * rig_from_imu.translation();
    const Eigen::Vector3d known_velocity = scale * known_state.velocity();
    ImuState state = known_state;
    Eigen::Vector3d position;
    if (forward) {
      position = known_position + known_velocity * dt + delta_p;
      state.velocity() = (known_velocity + delta_v) / scale;
    } else {
      const Eigen::Vector3d velocity = known_velocity - delta_v;
      position = known_position - velocity * dt - delta_p;
      state.velocity() = velocity / scale;
    }
    const Eigen::Vector3d center =
        (position - world_from_unknown * rig_from_imu.translation()) / scale;
    unknown_from_world.translation() = unknown_from_world.rotation() * -center;
    imu_states.emplace(unknown_id, state);
    ++num_propagated;
  };
  for (const RigImuEdges& rig_edges : rig_imu_edges) {
    for (const ImuEdge& edge : rig_edges.edges) {
      propagate(rig_edges, edge, /*forward=*/true);
    }
    for (auto it = rig_edges.edges.rbegin(); it != rig_edges.edges.rend();
         ++it) {
      propagate(rig_edges, *it, /*forward=*/false);
    }
  }
  return num_propagated;
}

}  // namespace

std::ostream& operator<<(std::ostream& stream,
                         const GlobalPositioningImuSummary& summary) {
  stream << "GlobalPositioningImuSummary(num_edges=" << summary.num_edges
         << ", num_used_edges=" << summary.num_used_edges
         << ", num_imu_frames=" << summary.num_imu_frames
         << ", num_propagated_frames=" << summary.num_propagated_frames
         << ", init_scale=" << summary.init_scale << ", scale=" << summary.scale
         << ", gravity_direction=[" << summary.gravity_direction.transpose()
         << "], position_rmse_init=" << summary.position_rmse_init
         << ", position_rmse_final=" << summary.position_rmse_final
         << ", num_vision_only_iterations="
         << summary.num_vision_only_iterations
         << ", num_joint_iterations=" << summary.num_joint_iterations
         << ", joint_converged=" << summary.joint_converged << ")";
  return stream;
}

bool RunGlobalPositioningWithImu(
    const GlobalPositionerOptions& options,
    const GlobalPositioningImuOptions& imu_options,
    const PoseGraph& pose_graph,
    const std::vector<RigImuEdges>& rig_imu_edges,
    Reconstruction& reconstruction,
    std::unordered_map<frame_t, ImuState>* imu_states_out,
    GlobalPositioningImuSummary* summary) {
  THROW_CHECK_GT(imu_options.direction_stddev, 0.0);
  GlobalPositioningImuSummary local_summary;
  if (summary == nullptr) {
    summary = &local_summary;
  }
  *summary = GlobalPositioningImuSummary();

  GlobalPositionerOptions positioner_options = options;
  if (imu_options.max_num_iterations > 0) {
    positioner_options.solver_options.max_num_iterations =
        imu_options.max_num_iterations;
  }
  auto positioner = GlobalPositioner::CreateDefault(
      positioner_options, pose_graph, reconstruction);
  ceres::Problem& problem = positioner->Problem();

  // Stage 1: vision-only global positioning.
  ceres::Solver::Summary vision_only_summary;
  ceres::Solve(positioner->SolverOptions(), &problem, &vision_only_summary);
  LOG(INFO) << "Vision-only global positioning: "
            << vision_only_summary.BriefReport();
  summary->num_vision_only_iterations = vision_only_summary.iterations.size();
  if (!vision_only_summary.IsSolutionUsable()) {
    LOG(ERROR) << "Vision-only global positioning failed";
    return false;
  }

  const std::vector<EdgeGeometry> geometries = CollectEdgeGeometry(
      rig_imu_edges, reconstruction, *positioner, &summary->num_edges);
  summary->num_used_edges = geometries.size();
  if (geometries.size() <
      static_cast<size_t>(std::max(1, imu_options.min_num_edges))) {
    LOG(ERROR) << "Only " << geometries.size() << " of " << summary->num_edges
               << " IMU edges are between positioned frames";
    positioner->Finalize(vision_only_summary);
    return false;
  }

  // Stage 2: inertial initialization at the vision-only frame centers.
  std::unordered_map<frame_t, Eigen::Vector3d> centers;
  for (const EdgeGeometry& geometry : geometries) {
    for (const frame_t frame_id :
         {geometry.edge->frame_id1, geometry.edge->frame_id2}) {
      centers[frame_id] = Eigen::Map<const Eigen::Vector3d>(
          positioner->FrameCenterParameterBlock(frame_id));
    }
  }
  InertialInitialization init;
  if (!InitializeInertial(
          geometries, centers, imu_options.init_window_duration, &init)) {
    LOG(ERROR) << "Inertial initialization failed";
    positioner->Finalize(vision_only_summary);
    return false;
  }
  summary->init_scale = init.scale;

  double log_scale = std::log(init.scale);
  Eigen::Vector3d gravity_direction = init.gravity_direction;
  std::unordered_map<frame_t, ImuState> imu_states;
  for (const EdgeGeometry& geometry : geometries) {
    const PreintegratedImuData& data = geometry.edge->data;
    for (const frame_t frame_id :
         {geometry.edge->frame_id1, geometry.edge->frame_id2}) {
      auto [it, inserted] = imu_states.try_emplace(frame_id);
      // The gyro bias only enters as the bias of the first state of an edge,
      // so it is taken from the outgoing edge.
      if (inserted || frame_id == geometry.edge->frame_id1) {
        it->second.velocity() = init.velocities.at(frame_id);
        it->second.bias_gyro() = data.biases.head<3>();
        it->second.bias_accel() = data.biases.tail<3>();
      }
    }
  }
  summary->num_imu_frames = imu_states.size();
  summary->position_rmse_init = PositionRMSE(
      geometries, centers, imu_states, log_scale, gravity_direction);

  std::shared_ptr<ceres::LossFunction> loss;
  if (imu_options.loss_scale > 0) {
    loss = std::make_shared<ceres::CauchyLoss>(imu_options.loss_scale);
  }
  // The point-to-camera residuals are in radians unless whitened.
  const double sqrt_weight =
      std::sqrt(imu_options.imu_weight) *
      (options.experimental_observation_stddev.has_value()
           ? 1.0
           : imu_options.direction_stddev);

  // Adds the IMU residuals and the parameterization of the IMU variables.
  const auto add_imu_to_problem = [&](ceres::Problem* target,
                                      bool fix_centers) {
    for (const EdgeGeometry& geometry : geometries) {
      const PreintegratedImuData& data = geometry.edge->data;
      const Eigen::Matrix<double, 9, 9> sqrt_info =
          sqrt_weight * ExtractPositionVelocityAccelBiasSqrtInformation(
                            data, imu_options.max_condition_number);
      double* center1 =
          positioner->FrameCenterParameterBlock(geometry.edge->frame_id1);
      double* center2 =
          positioner->FrameCenterParameterBlock(geometry.edge->frame_id2);
      target->AddResidualBlock(
          InertialGlobalPositioningCostFunctor::Create(
              &data,
              geometry.imu_from_rig,
              geometry.rig1_from_world,
              geometry.rig2_from_world,
              sqrt_info,
              /*imu_from_cam_is_metric=*/true),
          loss.get(),
          &log_scale,
          gravity_direction.data(),
          center1,
          imu_states.at(geometry.edge->frame_id1).params.data(),
          center2,
          imu_states.at(geometry.edge->frame_id2).params.data());
      if (fix_centers) {
        target->SetParameterBlockConstant(center1);
        target->SetParameterBlockConstant(center2);
      }
    }
    for (auto& [frame_id, imu_state] : imu_states) {
      if (imu_options.estimate_accel_bias &&
          imu_options.accel_bias_prior_stddev > 0) {
        target->AddResidualBlock(AccelBiasPriorCostFunctor::Create(
                                     imu_options.accel_bias_prior_stddev),
                                 nullptr,
                                 imu_state.params.data());
      }
      SetManifold(target,
                  imu_state.params.data(),
                  imu_options.estimate_accel_bias
                      ? CreateImuStateVelAccelBiasManifold()
                      : CreateSubsetManifold(9, {3, 4, 5, 6, 7, 8}));
    }
    SetManifold(target, gravity_direction.data(), CreateSphereManifold<3>());
  };

  // Stage 3: inertial-only refinement with fixed frame centers.
  if (imu_options.inertial_only_refinement) {
    ceres::Problem::Options problem_options;
    problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem inertial_problem(problem_options);
    add_imu_to_problem(&inertial_problem, /*fix_centers=*/true);
    // At the fixed vision-only centers, the edges would bias the scale of the
    // windowed initialization towards zero again.
    inertial_problem.SetParameterBlockConstant(&log_scale);
    ceres::Solver::Options solver_options;
    solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    solver_options.max_num_iterations = 100;
    solver_options.num_threads = positioner->SolverOptions().num_threads;
    solver_options.minimizer_progress_to_stdout = false;
    ceres::Solver::Summary inertial_summary;
    ceres::Solve(solver_options, &inertial_problem, &inertial_summary);
    LOG(INFO) << "Inertial-only refinement: " << inertial_summary.BriefReport()
              << ", scale " << std::exp(log_scale);
    if (!inertial_summary.IsSolutionUsable() || !std::isfinite(log_scale)) {
      LOG(ERROR) << "Inertial-only refinement failed";
      positioner->Finalize(vision_only_summary);
      return false;
    }
  }

  // Stage 4: joint solve.
  add_imu_to_problem(&problem, /*fix_centers=*/false);
  if (positioner->SolverOptions().linear_solver_ordering != nullptr) {
    positioner->ExtendParameterBlockOrdering();
  }
  ceres::Solver::Options joint_solver_options = positioner->SolverOptions();
  joint_solver_options.function_tolerance =
      std::min(joint_solver_options.function_tolerance,
               imu_options.joint_function_tolerance);
  ceres::Solver::Summary joint_summary;
  ceres::Solve(joint_solver_options, &problem, &joint_summary);
  LOG(INFO) << "Global positioning with IMU: " << joint_summary.BriefReport();
  summary->num_joint_iterations = joint_summary.iterations.size();
  summary->joint_converged =
      joint_summary.termination_type == ceres::CONVERGENCE;
  for (auto& [frame_id, center] : centers) {
    center = Eigen::Map<const Eigen::Vector3d>(
        positioner->FrameCenterParameterBlock(frame_id));
  }
  summary->position_rmse_final = PositionRMSE(
      geometries, centers, imu_states, log_scale, gravity_direction);
  summary->scale = std::exp(log_scale);
  summary->gravity_direction = gravity_direction;
  if (!joint_summary.IsSolutionUsable() || !std::isfinite(summary->scale)) {
    LOG(ERROR) << "Global positioning with IMU failed";
    return false;
  }
  if (!positioner->Finalize(joint_summary)) {
    return false;
  }

  summary->num_propagated_frames = PropagateUnobservedFrames(rig_imu_edges,
                                                             summary->scale,
                                                             gravity_direction,
                                                             reconstruction,
                                                             imu_states);
  summary->num_imu_frames = imu_states.size();

  if (imu_states_out != nullptr) {
    // Velocities in the units of the output reconstruction.
    const double velocity_scale =
        imu_options.apply_metric_scale ? summary->scale : 1.0;
    for (const auto& [frame_id, imu_state] : imu_states) {
      ImuState& out = (*imu_states_out)[frame_id];
      out = imu_state;
      out.velocity() *= velocity_scale;
    }
  }

  if (imu_options.apply_metric_scale) {
    // A constant sensor_from_rig is a metric calibration, which
    // Reconstruction::Transform would scale with the world.
    std::vector<std::pair<Rigid3d*, Eigen::Vector3d>> constant_translations;
    if (!options.refine_sensor_from_rig) {
      for (const auto& [rig_id, _] : reconstruction.Rigs()) {
        for (auto& [sensor_id, sensor_from_rig] :
             reconstruction.Rig(rig_id).NonRefSensors()) {
          if (sensor_from_rig.has_value()) {
            constant_translations.emplace_back(&*sensor_from_rig,
                                               sensor_from_rig->translation());
          }
        }
      }
    }
    reconstruction.Transform(Sim3d(summary->scale,
                                   Eigen::Quaterniond::Identity(),
                                   Eigen::Vector3d::Zero()));
    for (auto& [sensor_from_rig, translation] : constant_translations) {
      sensor_from_rig->translation() = translation;
    }
    reconstruction.SetHasMetricScale(true);
  }

  LOG(INFO) << *summary;
  return true;
}

}  // namespace colmap
