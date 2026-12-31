// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/rotation_averaging.h"
#include "colmap/util/hash_containers.h"

#include <optional>
#include <variant>

#include <Eigen/Sparse>

namespace colmap {

// L1-IRLS-specific rotation averaging options. Solver-agnostic options (e.g.,
// reweighting, skip_initialization, refine_sensor_from_rig) are in
// RotationEstimatorOptions.
struct L1IrlsRotationAveragerOptions {
  // Maximum number of times to run L1 minimization.
  int max_num_l1_iterations = 5;

  // Average step size threshold to terminate the L1 minimization.
  double l1_step_convergence_threshold = 0.001;

  // The number of iterative reweighted least squares iterations to perform.
  int max_num_irls_iterations = 100;

  // Average step size threshold to terminate the IRLS minimization.
  double irls_step_convergence_threshold = 0.001;

  // Scale of the Geman-McClure IRLS weight sigma^2 / (e^2 + sigma^2)^2, in
  // degrees. Unused by HALF_NORM.
  double irls_loss_parameter_sigma = 5.0;

  // Tikhonov ridge added to the diagonal of the normal equations A^T (W) A
  // before each Cholesky factorization in the L1 and IRLS phases. The
  // theoretical normal equations of a connected pose graph plus gauge fix are
  // positive definite, but supernodal Cholesky may still report "matrix not
  // positive definite" on poorly conditioned graphs (e.g., long sequential
  // video chains). Set to a small positive value (e.g., 1e-9) to stabilize
  // such systems. Zero disables regularization (no computational overhead).
  double ridge_regularization = 1e-9;

  // IRLS weight function.
  enum WeightType {
    // Geman-McClure weight from "Efficient and robust large-scale rotation
    // averaging" (Chatterjee et al., 2013)
    GEMAN_MCCLURE,
    // Half norm from "Robust Relative Rotation Averaging"
    // (Chatterjee et al., 2017)
    HALF_NORM,
  } weight_type = GEMAN_MCCLURE;
};

// Rotation averaging problem formulated as linear system A*x = b where:
//   x = [rig_from_world rotations, unknown cam_from_rig rotations]
//   b = residuals from relative rotation constraints
//   A = sparse matrix encoding constraint equations
class RotationAveragingProblem {
 public:
  // 1-DOF constraint when both frames have gravity priors.
  struct GravityAligned1DOF {
    double angle_cam2_from_cam1;  // Relative Y-axis rotation.
    double xz_error;              // Squared error in x,z axes for IRLS.
  };

  // 3-DOF constraint for general case (no gravity or partial gravity).
  struct Full3DOF {
    Eigen::Matrix3d R_cam2_from_cam1;
  };

  // Preprocessed constraint for an image pair, built once during setup.
  struct PairConstraint {
    image_t image_id1 = kInvalidImageId;
    image_t image_id2 = kInvalidImageId;
    // Starting offset in Residuals() (1 entry for 1-DOF, 3 entries for 3-DOF).
    // When IsDecoupled3DOF() is true, row_index / 3 is the corresponding row in
    // ConstraintMatrix().
    int row_index = -1;
    // Column indices for unknown cam_from_rig rotations (-1 if known).
    int cam1_from_rig_param_idx = -1;
    int cam2_from_rig_param_idx = -1;
    std::variant<GravityAligned1DOF, Full3DOF> constraint;
  };

  RotationAveragingProblem(const PoseGraph& pose_graph,
                           const std::vector<PosePrior>& pose_priors,
                           const RotationEstimatorOptions& options,
                           const FlatHashSet<image_t>& active_image_ids,
                           Reconstruction& reconstruction);

  // Computes residual vector b from current rotation estimates.
  void ComputeResiduals();

  // Updates rotation estimates by applying the solution step.
  void UpdateState(const Eigen::VectorXd& step);

  // Returns average rotation step size for convergence checking.
  double AverageStepSize(const Eigen::VectorXd& step) const;

  // Writes optimized rotations back to reconstruction.
  void ApplyResultsToReconstruction(Reconstruction& reconstruction);

  // Returns true when all active frames are unconstrained 3-DOF (no gravity
  // priors). In this mode the 3 axes decouple identically: ConstraintMatrix()
  // stores the M x K scalar incidence matrix A_scalar (with A = A_scalar ⊗
  // I_3), and ResidualReweighting() stores M scalar weights (one per 3-DOF
  // row).
  bool IsDecoupled3DOF() const { return is_decoupled_3dof_; }

  const Eigen::SparseMatrix<double>& ConstraintMatrix() const {
    return constraint_matrix_;
  }
  const Eigen::VectorXd& Residuals() const { return residuals_; }
  // Diagonal of the residual-space reweighting operator W (one weight per row
  // of ConstraintMatrix()), or nullopt when no reweighting is configured.
  const std::optional<Eigen::VectorXd>& ResidualReweighting() const {
    return residual_reweighting_;
  }
  // Constraint matrix A with the reweighting operator applied to its rows
  // (W * A), or the plain constraint matrix when no reweighting is configured.
  Eigen::SparseMatrix<double> WeightedConstraintMatrix() const;
  // Residual vector b with the reweighting operator applied (W * b), or the
  // plain residuals when no reweighting is configured.
  Eigen::VectorXd WeightedResiduals() const;
  // Weighted residuals reshaped as an M x 3 matrix for decoupled 3-DOF solves.
  Eigen::MatrixXd WeightedResidualsMatrix() const;
  int NumParameters() const {
    return static_cast<int>(estimated_rotations_.size());
  }
  int NumResiduals() const { return static_cast<int>(residuals_.size()); }
  int NumGaugeFixingResiduals() const { return num_gauge_fixing_residuals_; }
  const NodeHashMap<image_pair_t, PairConstraint>& PairConstraints() const {
    return pair_constraints_;
  }

 private:
  // Returns true if frame has gravity prior and gravity mode is enabled.
  bool HasFrameGravity(frame_t frame_id) const;

  // Allocates parameter indices for frames and cameras, initializes rotations.
  size_t AllocateParameters(const Reconstruction& reconstruction);

  // Builds PairConstraint for each valid image pair.
  void BuildPairConstraints(const PoseGraph& pose_graph,
                            const Reconstruction& reconstruction);

  // Builds sparse matrix A and the residual-space reweighting operator W.
  void BuildConstraintMatrix(size_t num_params,
                             const PoseGraph& pose_graph,
                             const Reconstruction& reconstruction);

  const RotationEstimatorOptions options_;

  // Pose priors indexed by frame ID.
  NodeHashMap<frame_t, const PosePrior*> frame_to_pose_prior_;

  // Linear system components.
  Eigen::SparseMatrix<double> constraint_matrix_;  // Matrix A (or A_scalar).
  Eigen::VectorXd residuals_;                      // Vector b.
  bool is_decoupled_3dof_ = false;

  // Optional reweighting operator W applied to the residual space (rows of A
  // and b); the solver works on the reweighted system min ||W (A x - b)||.
  // Populated when the reweighting scheme is not UNIFORM. Stored as the
  // diagonal of W (one weight per residual row).
  std::optional<Eigen::VectorXd> residual_reweighting_;

  // Current rotation estimates in tangent space (angle-axis).
  Eigen::VectorXd estimated_rotations_;

  // Parameter index mappings.
  NodeHashMap<frame_t, int> frame_id_to_param_idx_;
  NodeHashMap<camera_t, int> camera_id_to_param_idx_;

  // Preprocessed constraints for each image pair.
  NodeHashMap<image_pair_t, PairConstraint> pair_constraints_;

  // Gauge fixing (removes rotational ambiguity).
  frame_t fixed_frame_id_ = kInvalidFrameId;
  Eigen::Vector3d fixed_frame_rotation_;
  int num_gauge_fixing_residuals_ = 3;  // 1 for gravity-aligned, 3 otherwise.

  // Cached lookups for ComputeResiduals and UpdateState.
  NodeHashMap<image_t, frame_t> image_id_to_frame_id_;
  NodeHashMap<camera_t, rig_t> camera_id_to_rig_id_;
  NodeHashMap<camera_t, std::vector<frame_t>> camera_to_frame_ids_;

  // Active frames for the current solve.
  FlatHashSet<frame_t> active_frame_ids_;
};

// Solves the rotation averaging problem using L1 regression followed by IRLS.
class RotationAveragingSolver {
 public:
  explicit RotationAveragingSolver(const L1IrlsRotationAveragerOptions& options)
      : options_(options) {}

  // Solves the rotation averaging problem.
  bool Solve(RotationAveragingProblem& problem);

 private:
  // L1 robust loss minimization phase.
  bool SolveL1Regression(RotationAveragingProblem& problem);

  // Iteratively reweighted least squares phase.
  bool SolveIRLS(RotationAveragingProblem& problem);

  // Computes IRLS weights for all constraints.
  // Returns nullopt if any weight is NaN.
  std::optional<Eigen::VectorXd> ComputeIRLSWeights(
      const RotationAveragingProblem& problem, double sigma) const;

  const L1IrlsRotationAveragerOptions options_;
};

}  // namespace colmap
