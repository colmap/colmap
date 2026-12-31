// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/rotation_averaging_l1_irls.h"

#include "colmap/geometry/pose.h"
#include "colmap/math/math.h"
#include "colmap/math/random.h"
#include "colmap/optim/least_absolute_deviations.h"
#include "colmap/optim/sparse_cholesky.h"
#include "colmap/util/hash_containers.h"

#include <algorithm>
#include <limits>

namespace colmap {
namespace {

using RowMajorMatrixX3d =
    Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

// Computes the 1-DOF residual for gravity-aligned rotation constraints.
// Returns (angle_2 - angle_1) - angle_12, wrapped to [-π, π] with jitter
// near boundaries to avoid local minima.
double ComputeGravityAligned1DOFResidual(double angle_12,
                                         double angle_1,
                                         double angle_2) {
  double residual =
      std::remainder((angle_2 - angle_1) - angle_12, 2 * EIGEN_PI);

  // Inject random noise if the angle is too close to the boundary to break the
  // possible balance at the local minima.
  constexpr double kEps = 0.01;
  if (std::abs(residual) > EIGEN_PI - kEps) {
    const double jitter = RandomUniformReal(0.0, kEps);
    if (residual < 0) {
      residual += jitter;
    } else {
      residual -= jitter;
    }
  }

  return residual;
}

NodeHashMap<frame_t, const PosePrior*> ExtractFrameToPosePrior(
    const NodeHashMap<image_t, Image>& images,
    const std::vector<PosePrior>& pose_priors) {
  NodeHashMap<image_t, frame_t> image_to_frame;
  image_to_frame.reserve(images.size());
  for (const auto& [image_id, image] : images) {
    image_to_frame[image_id] = image.FrameId();
  }

  NodeHashMap<frame_t, const PosePrior*> frame_to_pose_prior;
  for (const auto& pose_prior : pose_priors) {
    if (pose_prior.corr_data_id.sensor_id.type == SensorType::CAMERA) {
      const image_t image_id = pose_prior.corr_data_id.id;
      const auto it = images.find(image_id);
      if (it == images.end()) continue;
      const Image& image = it->second;
      if (image.IsRefInFrame()) {
        const frame_t frame_id = image_to_frame.at(pose_prior.corr_data_id.id);
        THROW_CHECK(frame_to_pose_prior.emplace(frame_id, &pose_prior).second)
            << "Duplicate pose prior for frame" << frame_id;
      }
    }
  }

  return frame_to_pose_prior;
}

const Eigen::Vector3d* GetFrameGravityOrNull(
    const NodeHashMap<frame_t, const PosePrior*>& frame_to_pose_prior,
    frame_t frame_id) {
  auto it = frame_to_pose_prior.find(frame_id);
  if (it == frame_to_pose_prior.end() || !it->second->HasGravity()) {
    return nullptr;
  }
  return &it->second->gravity;
}

}  // namespace

RotationAveragingProblem::RotationAveragingProblem(
    const PoseGraph& pose_graph,
    const std::vector<PosePrior>& pose_priors,
    const RotationEstimatorOptions& options,
    const FlatHashSet<image_t>& active_image_ids,
    Reconstruction& reconstruction)
    : options_(options) {
  // Derive active_frame_ids from active_image_ids, and cache mappings.
  for (const image_t image_id : active_image_ids) {
    const auto& image = reconstruction.Image(image_id);
    const frame_t frame_id = image.FrameId();
    active_frame_ids_.insert(frame_id);
    image_id_to_frame_id_[image_id] = frame_id;
    camera_id_to_rig_id_[image.CameraId()] = image.FramePtr()->RigId();
  }

  frame_to_pose_prior_ =
      ExtractFrameToPosePrior(reconstruction.Images(), pose_priors);

  const size_t num_params = AllocateParameters(reconstruction);
  BuildPairConstraints(pose_graph, reconstruction);
  BuildConstraintMatrix(num_params, pose_graph, reconstruction);
}

bool RotationAveragingProblem::HasFrameGravity(frame_t frame_id) const {
  const auto it = frame_to_pose_prior_.find(frame_id);
  return options_.use_gravity && it != frame_to_pose_prior_.end() &&
         it->second->HasGravity();
}

size_t RotationAveragingProblem::AllocateParameters(
    const Reconstruction& reconstruction) {
  camera_id_to_param_idx_.reserve(reconstruction.NumCameras());
  estimated_rotations_.resize(6 * reconstruction.NumImages());

  // Identify cameras that need cam_from_rig estimation
  // (non-reference cameras without calibrated extrinsics).
  NodeHashMap<camera_t, Eigen::AngleAxisd> cam_from_rig_rotations;
  if (options_.refine_sensor_from_rig) {
    for (const auto& [camera_id, rig_id] : camera_id_to_rig_id_) {
      const sensor_t sensor_id(SensorType::CAMERA, camera_id);
      if (reconstruction.Rig(rig_id).IsRefSensor(sensor_id)) continue;

      const auto cam_from_rig =
          reconstruction.Rig(rig_id).MaybeSensorFromRig(sensor_id);
      if (!cam_from_rig.has_value() ||
          cam_from_rig.value().translation().hasNaN()) {
        if (camera_id_to_param_idx_.find(camera_id) ==
            camera_id_to_param_idx_.end()) {
          // Mark for later allocation (actual index set below).
          camera_id_to_param_idx_[camera_id] = -1;
          if (cam_from_rig.has_value()) {
            cam_from_rig_rotations[camera_id] =
                Eigen::AngleAxisd(cam_from_rig->rotation());
          }
        }
      }
    }
  }

  // Cache camera_id -> frame_id mapping for UpdateState cam_from_rig averaging.
  for (const frame_t frame_id : active_frame_ids_) {
    const auto& frame = reconstruction.Frame(frame_id);
    for (const auto& data_id : frame.ImageIds()) {
      const auto it = camera_id_to_param_idx_.find(
          reconstruction.Image(data_id.id).CameraId());
      if (it != camera_id_to_param_idx_.end()) {
        camera_to_frame_ids_[it->first].push_back(frame_id);
      }
    }
  }

  // Allocate frame parameters and cache frame info.
  size_t num_params = 0;
  bool has_gravity_frame = false;
  for (const frame_t frame_id : active_frame_ids_) {
    const auto& frame = reconstruction.Frame(frame_id);
    frame_id_to_param_idx_[frame_id] = num_params;

    const Eigen::Vector3d* frame_gravity =
        GetFrameGravityOrNull(frame_to_pose_prior_, frame_id);
    const bool has_gravity = HasFrameGravity(frame_id);

    if (has_gravity) {
      has_gravity_frame = true;
      // Gravity-aligned frame: 1-DOF (Y-axis rotation only).
      Eigen::Matrix3d rig_from_world_rotation;
      if (frame.MaybeRigFromWorld().has_value()) {
        rig_from_world_rotation =
            frame.RigFromWorld().rotation().toRotationMatrix();
      } else {
        rig_from_world_rotation = Eigen::Matrix3d::Identity();
      }
      estimated_rotations_[num_params] = YAxisAngleFromRotation(
          GravityAlignedRotation(*frame_gravity).transpose() *
          rig_from_world_rotation);
      num_params++;

      // Use first gravity-aligned frame as fixed frame.
      if (fixed_frame_id_ == kInvalidFrameId) {
        fixed_frame_rotation_ =
            Eigen::Vector3d(0, estimated_rotations_[num_params - 1], 0);
        fixed_frame_id_ = frame_id;
        num_gauge_fixing_residuals_ = 1;
      }
    } else {
      // General frame: 3-DOF.
      Eigen::AngleAxisd rig_from_world;
      if (frame.MaybeRigFromWorld().has_value()) {
        rig_from_world = Eigen::AngleAxisd(frame.RigFromWorld().rotation());
      } else {
        rig_from_world = Eigen::AngleAxisd::Identity();
      }
      estimated_rotations_.segment<3>(num_params) =
          rig_from_world.angle() * rig_from_world.axis();
      num_params += 3;
    }
  }

  // Allocate camera parameters (for unknown cam_from_rig rotations).
  for (auto& [camera_id, camera_param_idx] : camera_id_to_param_idx_) {
    camera_id_to_param_idx_[camera_id] = num_params;
    if (const auto it = cam_from_rig_rotations.find(camera_id);
        it != cam_from_rig_rotations.end()) {
      estimated_rotations_.segment<3>(num_params) =
          it->second.angle() * it->second.axis();
    } else {
      estimated_rotations_.segment<3>(num_params) = Eigen::Vector3d::Zero();
    }
    num_params += 3;
  }

  // If no gravity-aligned frame found, use first active frame as fixed.
  if (fixed_frame_id_ == kInvalidFrameId) {
    for (const frame_t frame_id : active_frame_ids_) {
      const auto& frame = reconstruction.Frame(frame_id);
      fixed_frame_id_ = frame_id;
      // Use identity rotation if frame doesn't have a pose yet.
      if (frame.HasPose()) {
        const Eigen::AngleAxisd rig_from_world(frame.RigFromWorld().rotation());
        fixed_frame_rotation_ = rig_from_world.angle() * rig_from_world.axis();
      } else {
        fixed_frame_rotation_ = Eigen::Vector3d::Zero();
      }
      num_gauge_fixing_residuals_ = 3;
      break;
    }
  }

  estimated_rotations_.conservativeResize(num_params);
  is_decoupled_3dof_ = (num_params > 0) && !has_gravity_frame;
  return num_params;
}

void RotationAveragingProblem::BuildPairConstraints(
    const PoseGraph& pose_graph, const Reconstruction& reconstruction) {
  int gravity_aligned_count = 0;

  for (const auto& [pair_id, edge] : pose_graph.ValidEdges()) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const auto& image1 = reconstruction.Image(image_id1);
    const auto& image2 = reconstruction.Image(image_id2);
    const auto& frame1 = *image1.FramePtr();
    const auto& frame2 = *image2.FramePtr();

    const int frame_param_idx1 = frame_id_to_param_idx_[frame1.FrameId()];
    const int frame_param_idx2 = frame_id_to_param_idx_[frame2.FrameId()];

    // Get known cam_from_rig transforms (nullopt for reference cameras or
    // cameras with unknown cam_from_rig that need to be estimated).
    std::optional<Rigid3d> cam1_from_rig1, cam2_from_rig2;

    if (!image1.IsRefInFrame()) {
      if (camera_id_to_param_idx_.find(image1.CameraId()) ==
          camera_id_to_param_idx_.end()) {
        cam1_from_rig1 = reconstruction.Rig(frame1.RigId())
                             .SensorFromRig(image1.CameraPtr()->SensorId());
      }
    }
    if (!image2.IsRefInFrame()) {
      if (camera_id_to_param_idx_.find(image2.CameraId()) ==
          camera_id_to_param_idx_.end()) {
        cam2_from_rig2 = reconstruction.Rig(frame2.RigId())
                             .SensorFromRig(image2.CameraPtr()->SensorId());
      }
    }

    // Skip self-loops within the same frame when both cam_from_rig are known.
    if (cam1_from_rig1.has_value() && cam2_from_rig2.has_value() &&
        frame_param_idx1 == frame_param_idx2) {
      continue;
    }

    // Compute relative rotation between rigs.
    Eigen::Matrix3d R_cam2_from_cam1 =
        (cam2_from_rig2.value_or(Rigid3d()).rotation().inverse() *
         edge.cam2_from_cam1.rotation() *
         cam1_from_rig1.value_or(Rigid3d()).rotation())
            .toRotationMatrix();

    const Eigen::Vector3d* frame_gravity1 =
        GetFrameGravityOrNull(frame_to_pose_prior_, frame1.FrameId());
    const Eigen::Vector3d* frame_gravity2 =
        GetFrameGravityOrNull(frame_to_pose_prior_, frame2.FrameId());

    // Apply gravity alignment transformations if available.
    if (options_.use_gravity) {
      if (frame_gravity1 != nullptr) {
        R_cam2_from_cam1 =
            R_cam2_from_cam1 * GravityAlignedRotation(*frame_gravity1);
      }
      if (frame_gravity2 != nullptr) {
        R_cam2_from_cam1 = GravityAlignedRotation(*frame_gravity2).transpose() *
                           R_cam2_from_cam1;
      }
    }

    // Create constraint based on gravity availability.
    PairConstraint& constraint = pair_constraints_[pair_id];
    constraint.image_id1 = image_id1;
    constraint.image_id2 = image_id2;
    if (options_.use_gravity && frame_gravity1 != nullptr &&
        frame_gravity2 != nullptr) {
      // Both frames have gravity: use 1-DOF constraint.
      gravity_aligned_count++;
      const Eigen::Vector3d aa = RotationMatrixToAngleAxis(R_cam2_from_cam1);
      constraint.constraint =
          GravityAligned1DOF{aa[1], aa[0] * aa[0] + aa[2] * aa[2]};
    } else {
      // General case: use 3-DOF constraint.
      constraint.constraint = Full3DOF{R_cam2_from_cam1};
    }
  }

  VLOG(2) << gravity_aligned_count << " image pairs are gravity aligned";
}

void RotationAveragingProblem::BuildConstraintMatrix(
    size_t num_params,
    const PoseGraph& pose_graph,
    const Reconstruction& reconstruction) {
  if (num_params == 0) {
    return;
  }

  // When all active frames are unconstrained 3-DOF, all three axes share the
  // exact same incidence structure and weights (A = A_scalar ⊗ I_3). Build the
  // M x K scalar matrix directly (1/3 rows, 1/3 cols, 1/3 normal-equation
  // nonzeros) and solve 3 RHS columns per factorization.
  if (is_decoupled_3dof_) {
    THROW_CHECK_EQ(num_params % 3, 0);
  }
  const int block_size = is_decoupled_3dof_ ? 1 : 3;
  const size_t num_cols = is_decoupled_3dof_ ? num_params / 3 : num_params;

  // Count coefficients for accurate reservation.
  size_t num_coeffs = is_decoupled_3dof_ ? 1 : num_gauge_fixing_residuals_;
  for (const auto& [pair_id, constraint] : pair_constraints_) {
    if (std::holds_alternative<GravityAligned1DOF>(constraint.constraint)) {
      num_coeffs += 2;
    } else {
      num_coeffs += 2 * block_size;
      if (camera_id_to_param_idx_.count(
              reconstruction.Image(constraint.image_id1).CameraId())) {
        num_coeffs += block_size;
      }
      if (camera_id_to_param_idx_.count(
              reconstruction.Image(constraint.image_id2).CameraId())) {
        num_coeffs += block_size;
      }
    }
  }

  std::vector<Eigen::Triplet<double>> coeffs;
  coeffs.reserve(num_coeffs);

  const auto add_3dof_block = [&](size_t row, int param_idx, double value) {
    if (is_decoupled_3dof_) {
      coeffs.emplace_back(row, param_idx / 3, value);
    } else {
      for (int i = 0; i < 3; ++i) {
        coeffs.emplace_back(row + i, param_idx + i, value);
      }
    }
  };

  size_t curr_row = 0;
  for (const auto& [pair_id, edge] : pose_graph.ValidEdges()) {
    if (pair_constraints_.find(pair_id) == pair_constraints_.end()) continue;

    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const auto& image1 = reconstruction.Image(image_id1);
    const auto& image2 = reconstruction.Image(image_id2);

    if (!active_frame_ids_.count(image1.FrameId()) ||
        !active_frame_ids_.count(image2.FrameId())) {
      continue;
    }

    const auto& frame1 = *image1.FramePtr();
    const auto& frame2 = *image2.FramePtr();
    const int frame_param_idx1 = frame_id_to_param_idx_[frame1.FrameId()];
    const int frame_param_idx2 = frame_id_to_param_idx_[frame2.FrameId()];

    // Look up camera parameter indices (-1 if cam_from_rig is known).
    int cam1_param_idx = -1;
    int cam2_param_idx = -1;
    if (auto it = camera_id_to_param_idx_.find(image1.CameraId());
        it != camera_id_to_param_idx_.end()) {
      cam1_param_idx = it->second;
    }
    if (auto it = camera_id_to_param_idx_.find(image2.CameraId());
        it != camera_id_to_param_idx_.end()) {
      cam2_param_idx = it->second;
    }

    PairConstraint& constraint = pair_constraints_[pair_id];
    constraint.row_index =
        static_cast<int>(is_decoupled_3dof_ ? 3 * curr_row : curr_row);
    constraint.cam1_from_rig_param_idx = cam1_param_idx;
    constraint.cam2_from_rig_param_idx = cam2_param_idx;

    if (std::holds_alternative<GravityAligned1DOF>(constraint.constraint)) {
      // 1-DOF constraint: single row.
      coeffs.emplace_back(curr_row, frame_param_idx1, -1);
      coeffs.emplace_back(curr_row, frame_param_idx2, 1);
      curr_row++;
    } else {
      // 3-DOF constraint: 1 scalar row when decoupled, 3 rows when coupled.
      const Eigen::Vector3d* frame_gravity1 =
          GetFrameGravityOrNull(frame_to_pose_prior_, frame1.FrameId());
      const Eigen::Vector3d* frame_gravity2 =
          GetFrameGravityOrNull(frame_to_pose_prior_, frame2.FrameId());

      if (!options_.use_gravity || frame_gravity1 == nullptr) {
        add_3dof_block(curr_row, frame_param_idx1, -1);
      } else {
        // Gravity-aligned frame1: only Y-axis contributes.
        coeffs.emplace_back(curr_row + 1, frame_param_idx1, -1);
      }

      if (!options_.use_gravity || frame_gravity2 == nullptr) {
        add_3dof_block(curr_row, frame_param_idx2, 1);
      } else {
        // Gravity-aligned frame2: only Y-axis contributes.
        coeffs.emplace_back(curr_row + 1, frame_param_idx2, 1);
      }

      // Add cam_from_rig terms if being estimated.
      if (cam1_param_idx != -1) {
        add_3dof_block(curr_row, cam1_param_idx, -1);
      }
      if (cam2_param_idx != -1) {
        add_3dof_block(curr_row, cam2_param_idx, 1);
      }

      curr_row += block_size;
    }
  }

  // Add gauge-fixing constraint for the fixed frame.
  const int fixed_frame_param_idx = frame_id_to_param_idx_[fixed_frame_id_];
  if (num_gauge_fixing_residuals_ == 1) {
    // 1-DOF gauge fix.
    coeffs.emplace_back(curr_row, fixed_frame_param_idx, 1);
    curr_row++;
  } else {
    // 3-DOF gauge fix.
    add_3dof_block(curr_row, fixed_frame_param_idx, 1);
    curr_row += block_size;
  }

  // Build sparse matrix.
  if (curr_row == 0) {
    return;
  }
  constraint_matrix_.resize(curr_row, num_cols);
  constraint_matrix_.setFromTriplets(coeffs.begin(), coeffs.end());

  // Initialize residual vector.
  residuals_.resize(is_decoupled_3dof_ ? 3 * curr_row : curr_row);

  // Optionally build the residual-space reweighting operator W (see
  // residual_reweighting_). Weights are normalized to (0, 1] for numerical
  // stability (a global scale leaves the minimizer unchanged). Only the rows
  // owned by a pair constraint are reweighted below; the gauge-fixing rows
  // (which are not part of pair_constraints_) retain their default weight of 1.
  if (options_.reweighting ==
      RotationAveragingReweighting::INLIER_MATCH_COUNT) {
    double max_num_matches = 0;
    for (const auto& [pair_id, constraint] : pair_constraints_) {
      if (constraint.row_index < 0) continue;
      max_num_matches = std::max(
          max_num_matches,
          static_cast<double>(pose_graph.Edges().at(pair_id).num_matches));
    }
    // The inlier match count (normalized to (0, 1]) is used directly as the
    // diagonal reweighting entry.
    Eigen::VectorXd reweighting_diagonal = Eigen::VectorXd::Ones(curr_row);
    if (max_num_matches > 0) {
      for (const auto& [pair_id, constraint] : pair_constraints_) {
        if (constraint.row_index < 0) continue;
        const double reweighting =
            static_cast<double>(pose_graph.Edges().at(pair_id).num_matches) /
            max_num_matches;
        if (is_decoupled_3dof_) {
          reweighting_diagonal[constraint.row_index / 3] = reweighting;
        } else if (std::holds_alternative<GravityAligned1DOF>(
                       constraint.constraint)) {
          reweighting_diagonal[constraint.row_index] = reweighting;
        } else {
          reweighting_diagonal.segment<3>(constraint.row_index)
              .setConstant(reweighting);
        }
      }
    }
    residual_reweighting_ = std::move(reweighting_diagonal);
  }
}

Eigen::SparseMatrix<double> RotationAveragingProblem::WeightedConstraintMatrix()
    const {
  if (residual_reweighting_.has_value()) {
    return residual_reweighting_->asDiagonal() * constraint_matrix_;
  }
  return constraint_matrix_;
}

Eigen::VectorXd RotationAveragingProblem::WeightedResiduals() const {
  if (residual_reweighting_.has_value()) {
    if (is_decoupled_3dof_) {
      Eigen::VectorXd weighted(residuals_.size());
      const int num_scalar_rows = static_cast<int>(constraint_matrix_.rows());
      for (int r = 0; r < num_scalar_rows; ++r) {
        weighted.segment<3>(3 * r) =
            (*residual_reweighting_)[r] * residuals_.segment<3>(3 * r);
      }
      return weighted;
    }
    return residual_reweighting_->cwiseProduct(residuals_);
  }
  return residuals_;
}

Eigen::MatrixXd RotationAveragingProblem::WeightedResidualsMatrix() const {
  THROW_CHECK(is_decoupled_3dof_);
  const int num_scalar_rows = static_cast<int>(constraint_matrix_.rows());
  Eigen::MatrixXd mat = Eigen::Map<const RowMajorMatrixX3d>(
      residuals_.data(), num_scalar_rows, 3);
  if (residual_reweighting_.has_value()) {
    mat = residual_reweighting_->asDiagonal() * mat;
  }
  return mat;
}

void RotationAveragingProblem::ComputeResiduals() {
  // Set PRNG seed for deterministic jitter injection.
  if (options_.random_seed >= 0) {
    SetPRNGSeed(static_cast<unsigned>(options_.random_seed));
  }

  for (const auto& [pair_id, constraint] : pair_constraints_) {
    const frame_t frame_id1 = image_id_to_frame_id_.at(constraint.image_id1);
    const frame_t frame_id2 = image_id_to_frame_id_.at(constraint.image_id2);
    const int frame_param_idx1 = frame_id_to_param_idx_.at(frame_id1);
    const int frame_param_idx2 = frame_id_to_param_idx_.at(frame_id2);

    if (const auto* constraint_1dof =
            std::get_if<GravityAligned1DOF>(&constraint.constraint)) {
      // 1-DOF case: compute Y-axis angle residual.
      residuals_[constraint.row_index] = ComputeGravityAligned1DOFResidual(
          constraint_1dof->angle_cam2_from_cam1,
          estimated_rotations_[frame_param_idx1],
          estimated_rotations_[frame_param_idx2]);
    } else if (const auto* full =
                   std::get_if<Full3DOF>(&constraint.constraint)) {
      // 3-DOF case: compute full rotation error.

      Eigen::Matrix3d estimated_cam1_from_world, estimated_cam2_from_world;

      const Eigen::Vector3d* frame_gravity1 =
          GetFrameGravityOrNull(frame_to_pose_prior_, frame_id1);
      const Eigen::Vector3d* frame_gravity2 =
          GetFrameGravityOrNull(frame_to_pose_prior_, frame_id2);

      if (options_.use_gravity && frame_gravity1 != nullptr) {
        estimated_cam1_from_world =
            RotationFromYAxisAngle(estimated_rotations_[frame_param_idx1]);
      } else {
        estimated_cam1_from_world = AngleAxisToRotationMatrix(
            estimated_rotations_.segment<3>(frame_param_idx1));
      }

      if (options_.use_gravity && frame_gravity2 != nullptr) {
        estimated_cam2_from_world =
            RotationFromYAxisAngle(estimated_rotations_[frame_param_idx2]);
      } else {
        estimated_cam2_from_world = AngleAxisToRotationMatrix(
            estimated_rotations_.segment<3>(frame_param_idx2));
      }

      if (constraint.cam1_from_rig_param_idx != -1) {
        estimated_cam1_from_world =
            AngleAxisToRotationMatrix(estimated_rotations_.segment<3>(
                constraint.cam1_from_rig_param_idx)) *
            estimated_cam1_from_world;
      }
      if (constraint.cam2_from_rig_param_idx != -1) {
        estimated_cam2_from_world =
            AngleAxisToRotationMatrix(estimated_rotations_.segment<3>(
                constraint.cam2_from_rig_param_idx)) *
            estimated_cam2_from_world;
      }

      residuals_.segment<3>(constraint.row_index) = -RotationMatrixToAngleAxis(
          estimated_cam2_from_world.transpose() * full->R_cam2_from_cam1 *
          estimated_cam1_from_world);
    } else {
      LOG(FATAL) << "Unknown constraint type";
    }
  }

  // Fixed frame residual.
  const int fixed_frame_param_idx = frame_id_to_param_idx_.at(fixed_frame_id_);
  if (num_gauge_fixing_residuals_ == 1) {
    residuals_[residuals_.size() - 1] =
        estimated_rotations_[fixed_frame_param_idx] - fixed_frame_rotation_[1];
  } else {
    residuals_.segment<3>(residuals_.size() - 3) = RotationMatrixToAngleAxis(
        AngleAxisToRotationMatrix(fixed_frame_rotation_).transpose() *
        AngleAxisToRotationMatrix(
            estimated_rotations_.segment<3>(fixed_frame_param_idx)));
  }
}

void RotationAveragingProblem::UpdateState(const Eigen::VectorXd& step) {
  // Update frame rotations.
  for (const auto& [frame_id, frame_param_idx] : frame_id_to_param_idx_) {
    if (!HasFrameGravity(frame_id)) {
      const Eigen::Matrix3d estimated_rig_from_world =
          AngleAxisToRotationMatrix(
              estimated_rotations_.segment<3>(frame_param_idx));
      estimated_rotations_.segment<3>(frame_param_idx) =
          RotationMatrixToAngleAxis(
              estimated_rig_from_world *
              AngleAxisToRotationMatrix(-step.segment<3>(frame_param_idx)));
    } else {
      estimated_rotations_[frame_param_idx] -= step[frame_param_idx];
    }
  }

  // Compute current frame rotations for cam_from_rig averaging.
  NodeHashMap<frame_t, Eigen::Matrix3d> frame_rotations;
  for (const auto& [frame_id, frame_param_idx] : frame_id_to_param_idx_) {
    if (!HasFrameGravity(frame_id)) {
      frame_rotations[frame_id] = AngleAxisToRotationMatrix(
          estimated_rotations_.segment<3>(frame_param_idx));
    } else {
      frame_rotations[frame_id] =
          RotationFromYAxisAngle(estimated_rotations_[frame_param_idx]);
    }
  }

  // Update the global rotations for cam_from_rig cameras.
  // Note: the update is non-trivial, and we need to average the rotations from
  // all the frames.
  for (const auto& [camera_id, camera_param_idx] : camera_id_to_param_idx_) {
    const Eigen::Matrix3d estimated_cam_from_rig = AngleAxisToRotationMatrix(
        estimated_rotations_.segment<3>(camera_param_idx));
    const Eigen::Matrix3d R_update =
        AngleAxisToRotationMatrix(-step.segment<3>(camera_param_idx));

    std::vector<Eigen::Quaterniond> rig_rotations;
    for (const frame_t frame_id : camera_to_frame_ids_[camera_id]) {
      const Eigen::Matrix3d& R = frame_rotations[frame_id];
      rig_rotations.push_back(Eigen::Quaterniond(estimated_cam_from_rig * R *
                                                 R_update * R.transpose()));
    }

    // Average the rotations for the rig.
    const Eigen::Quaterniond R_ave = AverageQuaternions(
        rig_rotations, std::vector<double>(rig_rotations.size(), 1));
    estimated_rotations_.segment<3>(camera_param_idx) =
        RotationMatrixToAngleAxis(R_ave.toRotationMatrix());
  }
}

double RotationAveragingProblem::AverageStepSize(
    const Eigen::VectorXd& step) const {
  double total_update = 0;
  for (const auto& [frame_id, frame_param_idx] : frame_id_to_param_idx_) {
    if (HasFrameGravity(frame_id)) {
      total_update += std::abs(step[frame_param_idx]);
    } else {
      total_update += step.segment<3>(frame_param_idx).norm();
    }
  }
  return total_update / frame_id_to_param_idx_.size();
}

void RotationAveragingProblem::ApplyResultsToReconstruction(
    Reconstruction& reconstruction) {
  const Eigen::Vector3d kUnknownTranslation =
      Eigen::Vector3d::Constant(std::numeric_limits<double>::quiet_NaN());

  for (const auto& [frame_id, frame_param_idx] : frame_id_to_param_idx_) {
    const Eigen::Vector3d* frame_gravity =
        GetFrameGravityOrNull(frame_to_pose_prior_, frame_id);

    if (HasFrameGravity(frame_id)) {
      reconstruction.Frame(frame_id).SetRigFromWorld(Rigid3d(
          Eigen::Quaterniond(
              GravityAlignedRotation(*frame_gravity) *
              RotationFromYAxisAngle(estimated_rotations_[frame_param_idx])),
          kUnknownTranslation));
    } else {
      reconstruction.Frame(frame_id).SetRigFromWorld(
          Rigid3d(Eigen::Quaterniond(AngleAxisToRotationMatrix(
                      estimated_rotations_.segment<3>(frame_param_idx))),
                  kUnknownTranslation));
    }
  }

  if (options_.refine_sensor_from_rig) {
    for (const auto& [rig_id, rig] : reconstruction.Rigs()) {
      for (const auto& [sensor_id, sensor] : rig.NonRefSensors()) {
        if (camera_id_to_param_idx_.find(sensor_id.id) ==
            camera_id_to_param_idx_.end()) {
          continue;  // Skip cameras that are not estimated.
        }
        Rigid3d cam_from_rig;
        cam_from_rig.rotation() =
            AngleAxisToRotationMatrix(estimated_rotations_.segment<3>(
                camera_id_to_param_idx_.at(sensor_id.id)));
        cam_from_rig.translation().setConstant(
            std::numeric_limits<double>::quiet_NaN());  // No translation yet.
        reconstruction.Rig(rig_id).SetSensorFromRig(sensor_id, cam_from_rig);
      }
    }
  }
}

bool RotationAveragingSolver::Solve(RotationAveragingProblem& problem) {
  if (options_.max_num_l1_iterations > 0) {
    VLOG(2) << "Solving L1 regression problem";
    if (!SolveL1Regression(problem)) {
      return false;
    }
  }

  if (options_.max_num_irls_iterations > 0) {
    VLOG(2) << "Solving IRLS problem";
    if (!SolveIRLS(problem)) {
      return false;
    }
  }

  return true;
}

bool RotationAveragingSolver::SolveL1Regression(
    RotationAveragingProblem& problem) {
  LeastAbsoluteDeviationSolver::Options l1_solver_options;
  l1_solver_options.max_num_iterations = 10;
  l1_solver_options.solver_type =
      LeastAbsoluteDeviationSolver::Options::SolverType::SupernodalCholmodLLT;
  l1_solver_options.ridge_regularization = options_.ridge_regularization;

  // For weighted rotation averaging, the row-scaled constraint matrix and
  // residuals solve the weighted problem min ||D(Ax-b)||_1 = sum_i w_i |r_i|.
  const Eigen::SparseMatrix<double> l1_matrix =
      problem.WeightedConstraintMatrix();

  LeastAbsoluteDeviationSolver l1_solver(l1_solver_options, l1_matrix);
  if (!l1_solver.Valid()) {
    LOG(ERROR) << "L1 regression linear solver factorization failed";
    return false;
  }

  double prev_norm = 0;
  double curr_norm = 0;

  Eigen::VectorXd step(problem.NumParameters());
  Eigen::MatrixXd step_mat;
  if (problem.IsDecoupled3DOF()) {
    step_mat.resize(l1_matrix.cols(), 3);
  }

  int iteration = 0;

  for (; iteration < options_.max_num_l1_iterations; iteration++) {
    VLOG(2) << "L1 ADMM iteration: " << iteration;

    problem.ComputeResiduals();

    prev_norm = curr_norm;

    if (problem.IsDecoupled3DOF()) {
      step_mat.setZero();
      if (!l1_solver.Solve(problem.WeightedResidualsMatrix(), &step_mat) ||
          step_mat.array().isNaN().any()) {
        LOG(ERROR) << "L1 regression solve failed (iteration " << iteration
                   << ")";
        return false;
      }
      Eigen::Map<RowMajorMatrixX3d>(step.data(), step_mat.rows(), 3) = step_mat;
      if (VLOG_IS_ON(2)) {
        const Eigen::Map<const RowMajorMatrixX3d> residuals_mat(
            problem.Residuals().data(), problem.ConstraintMatrix().rows(), 3);
        LOG(INFO) << "residual:"
                  << (problem.ConstraintMatrix() * step_mat - residuals_mat)
                         .array()
                         .abs()
                         .sum();
      }
    } else {
      step.setZero();
      if (!l1_solver.Solve(problem.WeightedResiduals(), &step) ||
          step.array().isNaN().any()) {
        LOG(ERROR) << "L1 regression solve failed (iteration " << iteration
                   << ")";
        return false;
      }
      if (VLOG_IS_ON(2)) {
        LOG(INFO) << "residual:"
                  << (problem.ConstraintMatrix() * step - problem.Residuals())
                         .array()
                         .abs()
                         .sum();
      }
    }

    curr_norm = step.norm();
    problem.UpdateState(step);

    // Check convergence.
    constexpr double kEps = 1e-12;
    if (problem.AverageStepSize(step) <
            options_.l1_step_convergence_threshold ||
        std::abs(prev_norm - curr_norm) < kEps) {
      if (std::abs(prev_norm - curr_norm) < kEps)
        LOG(INFO) << "std::abs(prev_norm - curr_norm) < " << kEps;
      iteration++;
      break;
    }
    l1_solver_options.max_num_iterations =
        std::min(l1_solver_options.max_num_iterations * 2, 100);
  }
  VLOG(2) << "L1 ADMM total iteration: " << iteration;
  return true;
}

std::optional<Eigen::VectorXd> RotationAveragingSolver::ComputeIRLSWeights(
    const RotationAveragingProblem& problem, double sigma) const {
  const bool decoupled = problem.IsDecoupled3DOF();
  const int num_rows = static_cast<int>(problem.ConstraintMatrix().rows());
  Eigen::VectorXd weights = Eigen::VectorXd::Ones(num_rows);

  for (const auto& [pair_id, constraint] : problem.PairConstraints()) {
    if (constraint.row_index < 0) {
      continue;
    }
    double err_squared = 0;
    bool is_1dof = false;

    if (const auto* c1 =
            std::get_if<RotationAveragingProblem::GravityAligned1DOF>(
                &constraint.constraint)) {
      // 1-DOF: Y-axis error plus xz_error.
      const double residual = problem.Residuals()[constraint.row_index];
      err_squared = residual * residual + c1->xz_error;
      is_1dof = true;
    } else {
      // 3-DOF: full rotation error.
      err_squared =
          problem.Residuals().segment<3>(constraint.row_index).squaredNorm();
    }

    // Compute the weight.
    double w = 0;
    if (options_.weight_type == L1IrlsRotationAveragerOptions::GEMAN_MCCLURE) {
      double tmp = err_squared + sigma * sigma;
      w = sigma * sigma / (tmp * tmp);
    } else if (options_.weight_type ==
               L1IrlsRotationAveragerOptions::HALF_NORM) {
      // Exponent for half-norm weight: (p - 2) / 2 where p = 0.5.
      constexpr double kHalfNormExponent = (0.5 - 2) / 2;
      w = std::pow(err_squared, kHalfNormExponent);
    }

    if (std::isnan(w)) {
      LOG(ERROR) << "nan weight!";
      return std::nullopt;
    }

    // Set weights for appropriate number of equations.
    if (decoupled) {
      weights[constraint.row_index / 3] = w;
    } else if (is_1dof) {
      weights[constraint.row_index] = w;
    } else {
      weights.segment<3>(constraint.row_index).setConstant(w);
    }
  }

  // Gauge-fixing rows retain their initial weight of 1.

  // Fold the residual-space reweighting W into the IRLS weights so the solver
  // can operate on the plain constraint matrix, scaling each robust weight by W
  // (gauge-fixing rows have W = 1 and are left unchanged).
  if (const auto& reweighting = problem.ResidualReweighting()) {
    weights.array() *= reweighting->array();
  }

  return weights;
}

bool RotationAveragingSolver::SolveIRLS(RotationAveragingProblem& problem) {
  SparseCholeskyWithFallbackSolver solver;
  bool pattern_analyzed = false;

  const double sigma = DegToRad(options_.irls_loss_parameter_sigma);

  // The constraint matrix A is constant across iterations; only the per-row
  // weights change. ComputeIRLSWeights folds the optional residual-space
  // reweighting W into the robust weights, so we solve the normal equations
  // A^T D A x = A^T D b directly with the plain constraint matrix.
  const Eigen::SparseMatrix<double>& constraint_matrix =
      problem.ConstraintMatrix();

  Eigen::SparseMatrix<double> at_weight;
  Eigen::SparseMatrix<double> at_weight_a;
  Eigen::VectorXd step(problem.NumParameters());
  Eigen::MatrixXd step_mat;
  Eigen::MatrixXd at_weight_residuals_mat;
  if (problem.IsDecoupled3DOF()) {
    step_mat.resize(constraint_matrix.cols(), 3);
    at_weight_residuals_mat.resize(constraint_matrix.cols(), 3);
  }

  int iteration = 0;
  for (iteration = 0; iteration < options_.max_num_irls_iterations;
       iteration++) {
    problem.ComputeResiduals();

    auto weights_irls = ComputeIRLSWeights(problem, sigma);
    if (!weights_irls) {
      return false;
    }

    // Optionally add a small Tikhonov ridge to stabilize poorly conditioned
    // but mathematically PD systems. When zero (default), no regularization
    // is added.
    at_weight = constraint_matrix.transpose() * weights_irls->asDiagonal();
    at_weight_a = at_weight * constraint_matrix;
    if (options_.ridge_regularization > 0) {
      for (int i = 0; i < at_weight_a.cols(); ++i) {
        at_weight_a.coeffRef(i, i) += options_.ridge_regularization;
      }
    }

    if (!pattern_analyzed) {
      solver.AnalyzePattern(at_weight_a);
      pattern_analyzed = true;
    }
    if (!solver.Factorize(at_weight_a)) {
      LOG(ERROR) << "IRLS Cholesky factorization failed (iteration "
                 << iteration << ")";
      return false;
    }

    if (problem.IsDecoupled3DOF()) {
      const Eigen::Map<const RowMajorMatrixX3d> residuals_view(
          problem.Residuals().data(), constraint_matrix.rows(), 3);
      at_weight_residuals_mat.noalias() = at_weight * residuals_view;
      if (!solver.Solve(at_weight_residuals_mat, &step_mat) ||
          step_mat.array().isNaN().any()) {
        LOG(ERROR) << "IRLS solve failed (iteration " << iteration << ")";
        return false;
      }
      Eigen::Map<RowMajorMatrixX3d>(step.data(), step_mat.rows(), 3) = step_mat;
    } else {
      const Eigen::VectorXd at_weight_residuals =
          at_weight * problem.Residuals();
      if (!solver.Solve(at_weight_residuals, &step) ||
          step.array().isNaN().any()) {
        LOG(ERROR) << "IRLS solve failed (iteration " << iteration << ")";
        return false;
      }
    }
    problem.UpdateState(step);

    const double avg_step = problem.AverageStepSize(step);
    VLOG(2) << "IRLS iteration " << iteration << ", average step: " << avg_step;

    if (avg_step < options_.irls_step_convergence_threshold) {
      iteration++;
      break;
    }
  }
  VLOG(2) << "IRLS total iteration: " << iteration;

  return true;
}

}  // namespace colmap
