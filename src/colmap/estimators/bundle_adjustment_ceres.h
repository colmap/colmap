// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/estimators/ceres_loss_function.h"
#include "colmap/geometry/sim3.h"
#include "colmap/math/math.h"

#include <optional>

#include <ceres/ceres.h>

namespace colmap {

// Ceres-specific bundle adjustment options.
struct CeresBundleAdjustmentOptions {
  // Loss function types: Trivial (non-robust) and robust loss functions.
  CeresLossFunctionType loss_function_type = CeresLossFunctionType::TRIVIAL;

  // Scaling factor determines residual at which robustification takes place.
  double loss_function_scale = 1.0;

  // Multiplier applied to the loss function output.
  double loss_function_weight = 1.0;

  // Loss function for prior position residuals.
  CeresLossFunctionType prior_position_loss_function_type =
      CeresLossFunctionType::TRIVIAL;

  // Threshold on the whitened residual for the robust position prior loss
  // (sqrt of chi-square 95% quantile for 3 DOF = 2.795).
  double prior_position_loss_scale = std::sqrt(kChiSquare95ThreeDof);

  // Whether to use Ceres' CUDA linear algebra library, if available.
  bool use_gpu = false;
  std::string gpu_index = "-1";

  // Ceres-Solver options.
  ceres::Solver::Options solver_options;

  // Heuristic threshold to switch from CPU to GPU based solvers.
  // Typically, the GPU is faster for large problems but the overhead of
  // transferring memory from the CPU to the GPU leads to better CPU performance
  // for small problems. This depends on the specific problem and hardware.
  int min_num_images_gpu_solver = 50;

  // Heuristic threshold on the minimum number of residuals to enable
  // multi-threading. Note that single-threaded is typically better for small
  // bundle adjustment problems due to the overhead of threading.
  int min_num_residuals_for_cpu_multi_threading = 50000;

  // Heuristic thresholds to switch between direct, sparse, and iterative
  // solvers. These thresholds may not be optimal for all types of problems.
  int max_num_images_direct_dense_cpu_solver = 50;
  int max_num_images_direct_sparse_cpu_solver = 1000;
  int max_num_images_direct_dense_gpu_solver = 200;
  int max_num_images_direct_sparse_gpu_solver = 4000;

  // Whether to automatically select solver type based on problem size.
  // When false, uses the linear_solver_type and preconditioner_type
  // from solver_options directly.
  bool auto_select_solver_type = true;

  CeresBundleAdjustmentOptions();

  // Create options tailored for given bundle adjustment config and problem.
  ceres::Solver::Options CreateSolverOptions(
      const BundleAdjustmentConfig& config,
      const ceres::Problem& problem) const;

  bool Check() const;
};

// Ceres-specific bundle adjustment summary with access to full solver details.
struct CeresBundleAdjustmentSummary : public BundleAdjustmentSummary {
  ceres::Solver::Summary ceres_summary;

  std::string BriefReport() const override;

  static std::shared_ptr<CeresBundleAdjustmentSummary> Create(
      ceres::Solver::Summary ceres_summary);
};

// Ceres-specific bundle adjuster with access to the underlying problem.
class CeresBundleAdjuster : public BundleAdjuster {
 public:
  using BundleAdjuster::BundleAdjuster;

  // Note: when NormalizedFromMetric() has a value, residuals in Problem() are
  // constructed in that internally normalized coordinate frame while
  // `reconstruction` holds metric parameter values outside `Solve()`; custom
  // residuals added to Problem() must transform metric constants by
  // NormalizedFromMetric(), and Problem() must not be evaluated directly on
  // metric parameters or passed to EstimateBACovarianceFromProblem.
  virtual std::shared_ptr<ceres::Problem>& Problem() = 0;

  // Internal similarity transform applied to `reconstruction` while
  // constructing and solving Problem() when metric priors are active, or
  // std::nullopt when Problem() operates directly in `reconstruction`'s frame.
  virtual std::optional<Sim3d> NormalizedFromMetric() const {
    return std::nullopt;
  }
};

std::unique_ptr<CeresBundleAdjuster> CreateDefaultCeresBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors = {});

void PrintSolverSummary(const ceres::Solver::Summary& summary,
                        const std::string& header);

// Optimizes a set of 3D points with all camera poses, rig extrinsics, and
// camera intrinsics held constant. Since each 3D point is completely decoupled,
// the Hessian is strictly 3x3 block-diagonal and solved in parallel via
// per-point Levenberg-Marquardt without constructing a Ceres problem.
void OptimizePoints3DWithFixedCameras(const std::vector<point3D_t>& point3D_ids,
                                      const BundleAdjustmentOptions& options,
                                      int num_threads,
                                      Reconstruction& reconstruction);

}  // namespace colmap
