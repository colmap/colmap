// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_ceres.h"

#include "colmap/estimators/alignment.h"
#include "colmap/estimators/ceres_loss_function.h"
#include "colmap/estimators/cost_functions/manifold.h"
#include "colmap/estimators/cost_functions/pose_prior.h"
#include "colmap/estimators/cost_functions/reprojection_error.h"
#include "colmap/estimators/cost_functions/utils.h"
#include "colmap/geometry/pose_prior.h"
#include "colmap/util/cuda.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/misc.h"
#include "colmap/util/threading.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>

namespace colmap {

namespace {

BundleAdjustmentTerminationType CeresTerminationTypeToTerminationType(
    ceres::TerminationType ceres_type) {
  switch (ceres_type) {
    case ceres::CONVERGENCE:
      return BundleAdjustmentTerminationType::CONVERGENCE;
    case ceres::NO_CONVERGENCE:
      return BundleAdjustmentTerminationType::NO_CONVERGENCE;
    case ceres::FAILURE:
      return BundleAdjustmentTerminationType::FAILURE;
    case ceres::USER_SUCCESS:
      return BundleAdjustmentTerminationType::USER_SUCCESS;
    case ceres::USER_FAILURE:
      return BundleAdjustmentTerminationType::USER_FAILURE;
  }
  LOG(FATAL_THROW) << "Unknown Ceres termination type: " << ceres_type;
  return BundleAdjustmentTerminationType::FAILURE;
}

}  // namespace

std::shared_ptr<CeresBundleAdjustmentSummary>
CeresBundleAdjustmentSummary::Create(ceres::Solver::Summary ceres_summary) {
  auto summary = std::make_shared<CeresBundleAdjustmentSummary>();
  summary->termination_type =
      CeresTerminationTypeToTerminationType(ceres_summary.termination_type);
  summary->num_residuals = ceres_summary.num_residuals_reduced;
  summary->ceres_summary = std::move(ceres_summary);
  return summary;
}

std::string CeresBundleAdjustmentSummary::BriefReport() const {
  return ceres_summary.BriefReport();
}

////////////////////////////////////////////////////////////////////////////////
// CeresBundleAdjustmentOptions
////////////////////////////////////////////////////////////////////////////////

CeresBundleAdjustmentOptions::CeresBundleAdjustmentOptions() {
  solver_options.function_tolerance = 0.0;
  solver_options.gradient_tolerance = 1e-4;
  solver_options.parameter_tolerance = 0.0;
  solver_options.logging_type = ceres::LoggingType::SILENT;
  solver_options.max_num_iterations = 100;
  solver_options.max_linear_solver_iterations = 200;
  solver_options.max_num_consecutive_invalid_steps = 10;
  solver_options.max_consecutive_nonmonotonic_steps = 10;
  // Bound the trust region so that LM keeps a minimum damping of
  // clamp(diag(J^T J), min_lm_diagonal, max_lm_diagonal) /
  // max_trust_region_radius. This regularizes directions that the problem
  // leaves unconstrained (e.g., the gauge when it is not fixed) and keeps the
  // free scale from sliding into a collapsed (zero-baseline) solution in
  // low-parallax problems.
  solver_options.max_trust_region_radius = 1e8;
  solver_options.num_threads = -1;
#if CERES_VERSION_MAJOR < 2
  solver_options.num_linear_solver_threads = -1;
#endif  // CERES_VERSION_MAJOR
}

ceres::Solver::Options CeresBundleAdjustmentOptions::CreateSolverOptions(
    const BundleAdjustmentConfig& config, const ceres::Problem& problem) const {
  ceres::Solver::Options custom_solver_options = solver_options;
  if (VLOG_IS_ON(2)) {
    custom_solver_options.minimizer_progress_to_stdout = true;
    custom_solver_options.logging_type =
        ceres::LoggingType::PER_MINIMIZER_ITERATION;
  }

  const int num_images = config.NumImages();
  const bool has_sparse =
      custom_solver_options.sparse_linear_algebra_library_type !=
      ceres::NO_SPARSE;

  int max_num_images_direct_dense_solver =
      max_num_images_direct_dense_cpu_solver;
  int max_num_images_direct_sparse_solver =
      max_num_images_direct_sparse_cpu_solver;

#ifdef COLMAP_CUDA_ENABLED
  bool cuda_solver_enabled = false;
  const bool cuda_solver_requested =
      use_gpu && num_images >= min_num_images_gpu_solver;
  const bool use_cuda_solver = cuda_solver_requested && GetNumCudaDevices() > 0;
  if (cuda_solver_requested && !use_cuda_solver) {
    LOG_FIRST_N(WARNING, 1)
        << "Requested to use GPU for bundle adjustment, but no CUDA GPU is "
           "available. Falling back to CPU-based solvers.";
  }

#if (CERES_VERSION_MAJOR >= 3 ||                                \
     (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 2)) && \
    !defined(CERES_NO_CUDA)
  if (use_cuda_solver) {
    cuda_solver_enabled = true;
    custom_solver_options.dense_linear_algebra_library_type = ceres::CUDA;
    max_num_images_direct_dense_solver = max_num_images_direct_dense_gpu_solver;
  }
#else
  if (use_gpu) {
    LOG_FIRST_N(WARNING, 1)
        << "Requested to use GPU for bundle adjustment, but Ceres was "
           "compiled without CUDA support. Falling back to CPU-based dense "
           "solvers.";
  }
#endif

#if (CERES_VERSION_MAJOR >= 3 ||                                \
     (CERES_VERSION_MAJOR == 2 && CERES_VERSION_MINOR >= 3)) && \
    !defined(CERES_NO_CUDSS)
  if (use_cuda_solver) {
    cuda_solver_enabled = true;
    custom_solver_options.sparse_linear_algebra_library_type =
        ceres::CUDA_SPARSE;
    max_num_images_direct_sparse_solver =
        max_num_images_direct_sparse_gpu_solver;
  }
#else
  if (use_gpu) {
    LOG_FIRST_N(WARNING, 1)
        << "Requested to use GPU for bundle adjustment, but Ceres was "
           "compiled without cuDSS support. Falling back to CPU-based sparse "
           "solvers.";
  }
#endif

  if (cuda_solver_enabled) {
    const std::vector<int> gpu_indices = CSVToVector<int>(gpu_index);
    THROW_CHECK_GT(gpu_indices.size(), 0);
    SetBestCudaDevice(gpu_indices[0]);
  }
#else
  if (use_gpu) {
    LOG_FIRST_N(WARNING, 1)
        << "Requested to use GPU for bundle adjustment, but COLMAP was "
           "compiled without CUDA support. Falling back to CPU-based "
           "solvers.";
  }
#endif  // COLMAP_CUDA_ENABLED

  // Auto-select solver type based on problem size, unless disabled.
  if (auto_select_solver_type) {
    if (num_images <= max_num_images_direct_dense_solver) {
      custom_solver_options.linear_solver_type = ceres::DENSE_SCHUR;
    } else if (has_sparse &&
               num_images <= max_num_images_direct_sparse_solver) {
      custom_solver_options.linear_solver_type = ceres::SPARSE_SCHUR;
    } else {  // Indirect sparse (preconditioned CG) solver.
      custom_solver_options.linear_solver_type = ceres::ITERATIVE_SCHUR;
      custom_solver_options.preconditioner_type = ceres::SCHUR_JACOBI;
    }
  }

  if (problem.NumResiduals() < min_num_residuals_for_cpu_multi_threading) {
    custom_solver_options.num_threads = 1;
#if CERES_VERSION_MAJOR < 2
    custom_solver_options.num_linear_solver_threads = 1;
#endif  // CERES_VERSION_MAJOR
  } else {
    custom_solver_options.num_threads =
        GetEffectiveNumThreads(custom_solver_options.num_threads);
#if CERES_VERSION_MAJOR < 2
    custom_solver_options.num_linear_solver_threads =
        GetEffectiveNumThreads(custom_solver_options.num_linear_solver_threads);
#endif  // CERES_VERSION_MAJOR
  }

  std::string solver_error;
  THROW_CHECK(custom_solver_options.IsValid(&solver_error)) << solver_error;
  return custom_solver_options;
}

bool CeresBundleAdjustmentOptions::Check() const {
  CHECK_OPTION(IsValidCeresLossFunction(
      loss_function_type, loss_function_scale, loss_function_weight));
  CHECK_OPTION_LT(max_num_images_direct_dense_cpu_solver,
                  max_num_images_direct_sparse_cpu_solver);
  CHECK_OPTION_LT(max_num_images_direct_dense_gpu_solver,
                  max_num_images_direct_sparse_gpu_solver);
  return true;
}

bool CeresPosePriorBundleAdjustmentOptions::Check() const {
  CHECK_OPTION_GT(prior_position_loss_scale, 0);
  CHECK_OPTION(IsValidCeresLossFunction(prior_position_loss_function_type,
                                        prior_position_loss_scale));
  return true;
}

namespace {

void ParameterizeCameras(const BundleAdjustmentOptions& options,
                         const BundleAdjustmentConfig& config,
                         const std::set<camera_t>& camera_ids,
                         Reconstruction& reconstruction,
                         ceres::Problem& problem) {
  const bool constant_camera = !options.refine_focal_length &&
                               !options.refine_principal_point &&
                               !options.refine_extra_params;
  for (const camera_t camera_id : camera_ids) {
    Camera& camera = reconstruction.Camera(camera_id);

    if (constant_camera || config.HasConstantCamIntrinsics(camera_id)) {
      problem.SetParameterBlockConstant(camera.params.data());
    } else {
      std::vector<int> const_camera_params;
      const_camera_params.reserve(camera.params.size());

      {
        // Metadata parameters (e.g. the (w, h) image dimensions of spherical
        // models) are sensor properties and are never optimized.
        const span<const size_t> params_idxs = camera.MetaDataParamsIdxs();
        const_camera_params.insert(
            const_camera_params.end(), params_idxs.begin(), params_idxs.end());
      }
      if (!options.refine_focal_length) {
        const span<const size_t> params_idxs = camera.FocalLengthIdxs();
        const_camera_params.insert(
            const_camera_params.end(), params_idxs.begin(), params_idxs.end());
      }
      if (!options.refine_principal_point) {
        const span<const size_t> params_idxs = camera.PrincipalPointIdxs();
        const_camera_params.insert(
            const_camera_params.end(), params_idxs.begin(), params_idxs.end());
      }
      if (!options.refine_extra_params) {
        const span<const size_t> params_idxs = camera.ExtraParamsIdxs();
        const_camera_params.insert(
            const_camera_params.end(), params_idxs.begin(), params_idxs.end());
      }

      if (const_camera_params.size() == camera.params.size()) {
        problem.SetParameterBlockConstant(camera.params.data());
      } else if (!const_camera_params.empty()) {
        SetManifold(
            &problem,
            camera.params.data(),
            CreateSubsetManifold(camera.params.size(), const_camera_params));
      }
    }
  }
}

// Soft prior on the parameters of a camera, weighted by a per-parameter
// standard deviation. An infinite standard deviation leaves the corresponding
// parameter unconstrained.
template <typename CameraModel>
using CameraParamsPriorCostFunctor =
    ScaleWeightedCostFunctor<NormalPriorCostFunctor<CameraModel::num_params>>;

// Adds a weighted prior residual block on the intrinsics of each camera. The
// residuals pull the focal length towards its current value (only for cameras
// with a prior focal length) and the principal point and extra parameters
// towards their default initialization values.
void AddCameraPriorsToProblem(const BundleAdjustmentOptions& options,
                              const BundleAdjustmentConfig& config,
                              const std::set<camera_t>& camera_ids,
                              Reconstruction& reconstruction,
                              ceres::LossFunction* loss_function,
                              ceres::Problem& problem) {
  const bool prior_focal_length =
      options.refine_focal_length && options.focal_length_prior_weight > 0;
  const bool prior_principal_point = options.refine_principal_point &&
                                     options.principal_point_prior_weight > 0;
  const bool prior_extra_params =
      options.refine_extra_params && options.extra_params_prior_weight > 0;
  if (!prior_focal_length && !prior_principal_point && !prior_extra_params) {
    return;
  }

  for (const camera_t camera_id : camera_ids) {
    Camera& camera = reconstruction.Camera(camera_id);
    if (config.HasConstantCamIntrinsics(camera_id) || !camera.IsPerspective()) {
      continue;
    }

    // Focal length and principal point weights directly multiply deviations
    // in pixels, so their standard deviations are in pixels too. Scale only
    // the dimensionless extra parameter deviations by the mean focal length at
    // the time the problem is constructed to obtain pixel-like residuals.
    const double mean_focal_length = camera.MeanFocalLength();

    // The principal point and extra parameters are pulled towards the values
    // the camera model initializes them to, which is not necessarily zero, e.g.
    // for the beta parameter of the EUCM model. The targets are clamped into
    // the valid parameter range, so that the prior never pulls a parameter
    // towards a value that HasBogusParams rejects or that BoundCameraParams
    // forbids.
    std::vector<double> default_params = CameraModelInitializeParams(
        camera.model_id, mean_focal_length, camera.width, camera.height);
    std::vector<double> lower_bounds;
    std::vector<double> upper_bounds;
    CameraModelParamsBounds(camera.model_id,
                            camera.width,
                            camera.height,
                            options.min_focal_length_ratio,
                            options.max_focal_length_ratio,
                            options.max_extra_param,
                            &lower_bounds,
                            &upper_bounds);
    for (size_t idx = 0; idx < default_params.size(); ++idx) {
      if (lower_bounds[idx] <= upper_bounds[idx]) {
        default_params[idx] = std::clamp(
            default_params[idx], lower_bounds[idx], upper_bounds[idx]);
      }
    }

    // Parameters without a prior get an infinite standard deviation, which the
    // cost functor inverts to a zero multiplier and thus leaves unconstrained.
    Eigen::VectorXd stddevs = Eigen::VectorXd::Constant(
        camera.params.size(), std::numeric_limits<double>::infinity());
    Eigen::VectorXd priors = Eigen::VectorXd::Zero(camera.params.size());
    bool has_prior = false;

    if (prior_focal_length && camera.HasPriorFocalLength()) {
      for (const size_t idx : camera.FocalLengthIdxs()) {
        stddevs[idx] = 1.0 / options.focal_length_prior_weight;
        priors[idx] = camera.params[idx];
        has_prior = true;
      }
    }

    if (prior_principal_point) {
      for (const size_t idx : camera.PrincipalPointIdxs()) {
        stddevs[idx] = 1.0 / options.principal_point_prior_weight;
        priors[idx] = default_params[idx];
        has_prior = true;
      }
    }

    if (prior_extra_params) {
      for (const size_t idx : camera.ExtraParamsIdxs()) {
        stddevs[idx] =
            1.0 / (options.extra_params_prior_weight * mean_focal_length);
        priors[idx] = default_params[idx];
        has_prior = true;
      }
    }

    if (!has_prior) {
      continue;
    }

    problem.AddResidualBlock(
        CreateCameraCostFunction<CameraParamsPriorCostFunctor>(
            camera.model_id, stddevs, priors),
        loss_function,
        camera.params.data());
  }
}

// Constrains the camera parameters to bounds that are consistent with
// Camera::HasBogusParams, such that the intrinsics cannot leave the region the
// bogus parameter filter considers valid. Parameters that already violate the
// bounds are clamped into them, because Ceres rejects infeasible starting
// points. Only parameter groups that are optimized are bounded, since bounding
// a group that ParameterizeCameras holds constant cannot have any effect.
void BoundCameraParams(const BundleAdjustmentOptions& options,
                       const std::set<camera_t>& camera_ids,
                       Reconstruction& reconstruction,
                       ceres::Problem& problem) {
  std::vector<double> lower_bounds;
  std::vector<double> upper_bounds;
  for (const camera_t camera_id : camera_ids) {
    Camera& camera = reconstruction.Camera(camera_id);
    if (!camera.IsPerspective() ||
        !problem.HasParameterBlock(camera.params.data()) ||
        problem.IsParameterBlockConstant(camera.params.data())) {
      continue;
    }

    CameraModelParamsBounds(camera.model_id,
                            camera.width,
                            camera.height,
                            options.min_focal_length_ratio,
                            options.max_focal_length_ratio,
                            options.max_extra_param,
                            &lower_bounds,
                            &upper_bounds);

    const auto bound_param = [&camera, &problem, &lower_bounds, &upper_bounds](
                                 const size_t idx) {
      const double lower = lower_bounds[idx];
      const double upper = upper_bounds[idx];
      // Ordered explicitly, because std::clamp is undefined for an empty
      // interval, e.g. for a strictly positive parameter with a
      // max_extra_param of zero.
      camera.params[idx] = std::max(std::min(camera.params[idx], upper), lower);
      if (upper <= lower) {
        // Ceres rejects a degenerate interval as infeasible. The clamp
        // above already pins the parameter to the closest feasible value.
        return;
      }
      if (std::isfinite(lower)) {
        problem.SetParameterLowerBound(camera.params.data(), idx, lower);
      }
      if (std::isfinite(upper)) {
        problem.SetParameterUpperBound(camera.params.data(), idx, upper);
      }
    };

    if (options.refine_focal_length) {
      for (const size_t idx : camera.FocalLengthIdxs()) {
        bound_param(idx);
      }
    }

    if (options.refine_principal_point) {
      for (const size_t idx : camera.PrincipalPointIdxs()) {
        bound_param(idx);
      }
    }

    if (options.refine_extra_params) {
      for (const size_t idx : camera.ExtraParamsIdxs()) {
        bound_param(idx);
      }
    }
  }
}

void ParameterizeRigsAndFrames(const BundleAdjustmentOptions& options,
                               const BundleAdjustmentConfig& config,
                               const std::set<image_t>& image_ids,
                               Reconstruction& reconstruction,
                               ceres::Problem& problem) {
  FlatHashSet<rig_t> parameterized_rig_ids;
  FlatHashSet<sensor_t> parameterized_sensor_ids;
  FlatHashSet<frame_t> parameterized_frame_ids;
  for (const image_t image_id : image_ids) {
    Image& image = reconstruction.Image(image_id);
    parameterized_rig_ids.insert(image.FramePtr()->RigId());

    // Parameterize sensor_from_rig.
    const sensor_t sensor_id = image.CameraPtr()->SensorId();
    const bool not_parameterized_before =
        parameterized_sensor_ids.insert(sensor_id).second;
    if (not_parameterized_before && !image.IsRefInFrame()) {
      Rigid3d& sensor_from_rig =
          image.FramePtr()->RigPtr()->SensorFromRig(sensor_id);
      // CostFunction assumes unit quaternions.
      sensor_from_rig.rotation().normalize();
      if (problem.HasParameterBlock(sensor_from_rig.params.data())) {
        SetManifold(&problem,
                    sensor_from_rig.params.data(),
                    CreateProductManifold(CreateEigenQuaternionManifold(),
                                          CreateEuclideanManifold<3>()));
        if (!options.refine_sensor_from_rig ||
            config.HasConstantSensorFromRigPose(sensor_id)) {
          problem.SetParameterBlockConstant(sensor_from_rig.params.data());
        }
      }
    }

    // Parameterize rig_from_world.
    if (parameterized_frame_ids.insert(image.FrameId()).second) {
      Rigid3d& rig_from_world = image.FramePtr()->RigFromWorld();
      // CostFunction assumes unit quaternions.
      rig_from_world.rotation().normalize();
      if (problem.HasParameterBlock(rig_from_world.params.data())) {
        if (!options.refine_rig_from_world ||
            config.HasConstantRigFromWorldPose(image.FrameId())) {
          problem.SetParameterBlockConstant(rig_from_world.params.data());
        } else if (options.constant_rig_from_world_rotation) {
          SetManifold(&problem,
                      rig_from_world.params.data(),
                      CreateSubsetManifold(7, {0, 1, 2, 3}));
        } else {
          SetManifold(&problem,
                      rig_from_world.params.data(),
                      CreateProductManifold(CreateEigenQuaternionManifold(),
                                            CreateEuclideanManifold<3>()));
        }
      }
    }
  }

  // Set the rig poses as constant, if the reference sensor is not part of the
  // problem. Otherwise, the relative pose between the sensors is not well
  // constrained. Notice that this does not handle degenerate configurations and
  // assumes the observations in the problem constrain the relative poses
  // sufficiently.
  for (const rig_t rig_id : parameterized_rig_ids) {
    Rig& rig = reconstruction.Rig(rig_id);
    if (parameterized_sensor_ids.count(rig.RefSensorId()) != 0) {
      continue;
    }
    for (auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
      THROW_CHECK(sensor_from_rig.has_value());
      if (problem.HasParameterBlock(sensor_from_rig->params.data())) {
        problem.SetParameterBlockConstant(sensor_from_rig->params.data());
      }
    }
  }
}

void ParameterizePoints(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    const FlatHashMap<point3D_t, size_t>& point3D_num_observations,
    Reconstruction& reconstruction,
    ceres::Problem& problem) {
  for (const auto& [point3D_id, num_observations] : point3D_num_observations) {
    Point3D& point3D = reconstruction.Point3D(point3D_id);
    if (!options.refine_points3D || point3D.track.Length() > num_observations) {
      problem.SetParameterBlockConstant(point3D.xyz.data());
    }
  }

  for (const point3D_t point3D_id : config.ConstantPoints()) {
    Point3D& point3D = reconstruction.Point3D(point3D_id);
    problem.SetParameterBlockConstant(point3D.xyz.data());
  }
}

std::shared_ptr<CeresBundleAdjustmentSummary> CreateSummaryAndLogFailure(
    ceres::Solver::Summary ceres_summary, const std::string& context) {
  auto summary = CeresBundleAdjustmentSummary::Create(std::move(ceres_summary));
  if (!summary->IsSolutionUsable()) {
    LOG(ERROR) << context << " failed: " << summary->ceres_summary.message;
  }
  return summary;
}

class CancellationCallback : public ceres::IterationCallback {
 public:
  explicit CancellationCallback(std::function<bool()> check_if_stopped)
      : check_if_stopped_(std::move(check_if_stopped)) {}

  ceres::CallbackReturnType operator()(
      const ceres::IterationSummary&) override {
    return check_if_stopped_ && check_if_stopped_()
               ? ceres::SOLVER_TERMINATE_SUCCESSFULLY
               : ceres::SOLVER_CONTINUE;
  }

 private:
  std::function<bool()> check_if_stopped_;
};

ceres::Solver::Summary SolveWithGpuFallback(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    ceres::Problem* problem) {
  CancellationCallback cancellation_callback(options.check_if_stopped);
  ceres::Solver::Options solver_options =
      options.ceres->CreateSolverOptions(config, *problem);
  if (options.check_if_stopped) {
    solver_options.callbacks.push_back(&cancellation_callback);
  }

  ceres::Solver::Summary ceres_summary;
  ceres::Solve(solver_options, problem, &ceres_summary);

  if (ceres_summary.termination_type == ceres::FAILURE &&
      options.ceres->use_gpu) {
    const std::string& msg = ceres_summary.message;
    if (msg.find("CUDA initialization failed") != std::string::npos ||
        msg.find("non-numeric") != std::string::npos ||
        msg.find("Unable to create Jacobian") != std::string::npos) {
      LOG(WARNING) << "GPU bundle adjustment failed (" << msg
                   << "), retrying with CPU.";
      auto cpu_options =
          std::make_shared<CeresBundleAdjustmentOptions>(*options.ceres);
      cpu_options->use_gpu = false;
      ceres::Solver::Options cpu_solver_options =
          cpu_options->CreateSolverOptions(config, *problem);
      if (options.check_if_stopped) {
        cpu_solver_options.callbacks.push_back(&cancellation_callback);
      }
      ceres::Solve(cpu_solver_options, problem, &ceres_summary);
    }
  }

  return ceres_summary;
}

// Returns the 3D point observed by the 2D point if it is part of the problem.
Point3D* FindPoint3DInProblem(const Point2D& point2D,
                              Reconstruction& reconstruction,
                              const BundleAdjustmentConfig& config,
                              const BundleAdjustmentOptions& options) {
  if (!point2D.HasPoint3D() || config.IsIgnoredPoint(point2D.point3D_id)) {
    return nullptr;
  }
  Point3D& point3D = reconstruction.Point3D(point2D.point3D_id);
  THROW_CHECK_GT(point3D.track.Length(), 1);
  if (options.min_track_length > 0 &&
      static_cast<int>(point3D.track.Length()) < options.min_track_length) {
    return nullptr;
  }
  return &point3D;
}

bool HasVariableRigFromWorldPose(const BundleAdjustmentOptions& options,
                                 const BundleAdjustmentConfig& config,
                                 const Reconstruction& reconstruction) {
  return options.refine_rig_from_world &&
         !options.constant_rig_from_world_rotation &&
         std::any_of(config.Images().begin(),
                     config.Images().end(),
                     [&](const image_t image_id) {
                       return !config.HasConstantRigFromWorldPose(
                           reconstruction.Image(image_id).FrameId());
                     });
}

std::vector<PosePrior> FilterPosePriorsInConfig(
    std::vector<PosePrior> pose_priors, const BundleAdjustmentConfig& config) {
  pose_priors.erase(
      std::remove_if(pose_priors.begin(),
                     pose_priors.end(),
                     [&](const PosePrior& pose_prior) {
                       return !pose_prior.HasPosition() ||
                              pose_prior.corr_data_id.sensor_id.type !=
                                  SensorType::CAMERA ||
                              !config.HasImage(pose_prior.corr_data_id.id);
                     }),
      pose_priors.end());
  return pose_priors;
}

bool AlignReconstruction(const RANSACOptions& ransac_options,
                         const std::vector<PosePrior>& pose_priors,
                         Reconstruction& reconstruction) {
  Sim3d metric_from_orig;
  if (!AlignReconstructionToPosePriors(
          reconstruction, pose_priors, ransac_options, &metric_from_orig)) {
    LOG(WARNING) << "Alignment w.r.t. prior positions failed";
    return false;
  }
  reconstruction.Transform(metric_from_orig);

  // Compute alignment error w.r.t. prior positions.
  if (VLOG_IS_ON(2)) {
    std::vector<double> verr2_wrt_prior;
    verr2_wrt_prior.reserve(pose_priors.size());
    for (const auto& pose_prior : pose_priors) {
      const auto& image = reconstruction.Image(pose_prior.corr_data_id.id);
      verr2_wrt_prior.push_back(
          (image.ProjectionCenter() - pose_prior.position).squaredNorm());
    }
    VLOG(2) << "Alignment error w.r.t. prior positions:\n"
            << "  - rmse:   " << std::sqrt(Mean(verr2_wrt_prior)) << '\n'
            << "  - median: " << std::sqrt(Median(verr2_wrt_prior)) << '\n';
  }

  return true;
}

template <typename CostFunctor>
ceres::CostFunction* CreatePositionPriorCostFunction(
    const PosePrior& pose_prior, const Sim3d& normalized_from_metric) {
  const Eigen::Vector3d normalized_position =
      normalized_from_metric * pose_prior.position;
  const Eigen::Matrix3d normalized_from_metric_scaled_rotation =
      normalized_from_metric.scale() *
      normalized_from_metric.rotation().toRotationMatrix();
  return CovarianceWeightedCostFunctor<CostFunctor>::Create(
      normalized_from_metric_scaled_rotation * pose_prior.position_covariance *
          normalized_from_metric_scaled_rotation.transpose(),
      normalized_position);
}

struct RestoreMetricGuard {
  Reconstruction& reconstruction;
  const std::optional<Sim3d>& normalized_from_metric;
  ~RestoreMetricGuard() {
    if (normalized_from_metric.has_value()) {
      reconstruction.Transform(Inverse(*normalized_from_metric));
    }
  }
};

class DefaultBundleAdjuster : public CeresBundleAdjuster {
 public:
  DefaultBundleAdjuster(const BundleAdjustmentOptions& options,
                        const BundleAdjustmentConfig& config,
                        Reconstruction& reconstruction)
      : CeresBundleAdjuster(options, config),
        loss_function_(
            CreateCeresLossFunction(options_.ceres->loss_function_type,
                                    options_.ceres->loss_function_scale,
                                    options_.ceres->loss_function_weight)),
        camera_prior_loss_function_(std::make_unique<ceres::HuberLoss>(1.0)) {
    VLOG(2) << "Creating Ceres bundle adjuster";
    ceres::Problem::Options problem_options;
    problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    problem_ = std::make_shared<ceres::Problem>(problem_options);

    // Verify that reconstruction is internally consistent.
    THROW_CHECK(reconstruction.IsValid());

    // Set up problem.
    // Warning: AddPointsToProblem assumes that AddImageToProblem is called
    // first. Do not change order of instructions!
    for (const image_t image_id : config_.Images()) {
      AddImageToProblem(image_id, reconstruction);
    }
    for (const auto point3D_id : config_.VariablePoints()) {
      AddPointToProblem(point3D_id, reconstruction);
    }
    for (const auto point3D_id : config_.ConstantPoints()) {
      AddPointToProblem(point3D_id, reconstruction);
    }

    ParameterizeCameras(options_,
                        config_,
                        parameterized_camera_ids_,
                        reconstruction,
                        *problem_);

    // Bound the camera parameters before adding the priors, so that the priors
    // are anchored at feasible values. Notice that BoundCameraParams() clamps
    // the input camera parameters to the valid range.
    if (options_.bound_camera_params) {
      BoundCameraParams(
          options_, parameterized_camera_ids_, reconstruction, *problem_);
    }

    AddCameraPriorsToProblem(options_,
                             config_,
                             parameterized_camera_ids_,
                             reconstruction,
                             camera_prior_loss_function_.get(),
                             *problem_);

    ParameterizeRigsAndFrames(
        options_, config_, parameterized_image_ids_, reconstruction, *problem_);
    ParameterizePoints(options_,
                       config_,
                       point3D_num_observations_,
                       reconstruction,
                       *problem_);
  }

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    if (problem_->NumResiduals() == 0) {
      return std::make_shared<BundleAdjustmentSummary>();
    }

    ceres::Solver::Summary ceres_summary =
        SolveWithGpuFallback(options_, config_, problem_.get());

    if (options_.print_summary || VLOG_IS_ON(1)) {
      PrintSolverSummary(ceres_summary, "Bundle adjustment report");
    }

    return CreateSummaryAndLogFailure(std::move(ceres_summary),
                                      "Bundle adjustment");
  }

  std::shared_ptr<ceres::Problem>& Problem() override { return problem_; }

  const std::set<image_t>& ParameterizedImageIds() const {
    return parameterized_image_ids_;
  }

  void AddImageToProblem(const image_t image_id,
                         Reconstruction& reconstruction) {
    Image& image = reconstruction.Image(image_id);

    if (image.IsRefInFrame()) {
      AddImageWithTrivialFrame(image, reconstruction);
    } else {
      AddImageWithNonTrivialFrame(image, reconstruction);
    }
  }

  void AddImageWithTrivialFrame(Image& image, Reconstruction& reconstruction) {
    Camera& camera = *image.CameraPtr();

    const bool constant_cam_from_world =
        !options_.refine_rig_from_world ||
        config_.HasConstantRigFromWorldPose(image.FrameId());

    THROW_CHECK(image.IsRefInFrame());
    Rigid3d& rig_from_world = image.FramePtr()->RigFromWorld();

    // Add residuals to bundle adjustment problem.
    size_t num_observations = 0;
    for (const Point2D& point2D : image.Points2D()) {
      Point3D* point3D =
          FindPoint3DInProblem(point2D, reconstruction, config_, options_);
      if (point3D == nullptr) {
        continue;
      }

      num_observations += 1;
      point3D_num_observations_[point2D.point3D_id] += 1;

      if (constant_cam_from_world) {
        problem_->AddResidualBlock(
            CreateCameraCostFunction<ReprojErrorConstantPoseCostFunctor>(
                camera.model_id, point2D.xy, rig_from_world),
            loss_function_.get(),
            point3D->xyz.data(),
            camera.params.data());
      } else {
        problem_->AddResidualBlock(
            CreateCameraCostFunction<ReprojErrorCostFunctor>(camera.model_id,
                                                             point2D.xy),
            loss_function_.get(),
            point3D->xyz.data(),
            rig_from_world.params.data(),
            camera.params.data());
      }
    }

    if (num_observations > 0) {
      parameterized_camera_ids_.insert(image.CameraId());
      parameterized_image_ids_.insert(image.ImageId());
    }
  }

  void AddImageWithNonTrivialFrame(Image& image,
                                   Reconstruction& reconstruction) {
    Camera& camera = *image.CameraPtr();
    const sensor_t sensor_id = camera.SensorId();

    const bool constant_sensor_from_rig =
        !options_.refine_sensor_from_rig ||
        config_.HasConstantSensorFromRigPose(sensor_id);
    const bool constant_rig_from_world =
        !options_.refine_rig_from_world ||
        config_.HasConstantRigFromWorldPose(image.FrameId());

    THROW_CHECK(!image.IsRefInFrame());
    Rigid3d& sensor_from_rig =
        image.FramePtr()->RigPtr()->SensorFromRig(sensor_id);
    Rigid3d& rig_from_world = image.FramePtr()->RigFromWorld();
    const std::optional<Rigid3d> cam_from_world =
        (constant_sensor_from_rig && constant_rig_from_world)
            ? std::make_optional<Rigid3d>(sensor_from_rig * rig_from_world)
            : std::nullopt;

    // Add residuals to bundle adjustment problem.
    size_t num_observations = 0;
    for (const Point2D& point2D : image.Points2D()) {
      Point3D* point3D =
          FindPoint3DInProblem(point2D, reconstruction, config_, options_);
      if (point3D == nullptr) {
        continue;
      }

      num_observations += 1;
      point3D_num_observations_[point2D.point3D_id] += 1;

      // The !constant_sensor_from_rig && constant_rig_from_world is
      // rare enough that we do not have a specialized cost function for it.
      if (constant_sensor_from_rig && constant_rig_from_world) {
        problem_->AddResidualBlock(
            CreateCameraCostFunction<ReprojErrorConstantPoseCostFunctor>(
                camera.model_id, point2D.xy, cam_from_world.value()),
            loss_function_.get(),
            point3D->xyz.data(),
            camera.params.data());
      } else if (!constant_rig_from_world && constant_sensor_from_rig) {
        problem_->AddResidualBlock(
            CreateCameraCostFunction<RigReprojErrorConstantRigCostFunctor>(
                camera.model_id, point2D.xy, sensor_from_rig),
            loss_function_.get(),
            point3D->xyz.data(),
            rig_from_world.params.data(),
            camera.params.data());
      } else {
        problem_->AddResidualBlock(
            CreateCameraCostFunction<RigReprojErrorCostFunctor>(camera.model_id,
                                                                point2D.xy),
            loss_function_.get(),
            point3D->xyz.data(),
            sensor_from_rig.params.data(),
            rig_from_world.params.data(),
            camera.params.data());
      }
    }

    if (num_observations > 0) {
      parameterized_camera_ids_.insert(image.CameraId());
      parameterized_image_ids_.insert(image.ImageId());
    }
  }

  void AddPointToProblem(const point3D_t point3D_id,
                         Reconstruction& reconstruction) {
    THROW_CHECK(!config_.IsIgnoredPoint(point3D_id));
    Point3D& point3D = reconstruction.Point3D(point3D_id);

    // Skip points with track length below minimum.
    if (options_.min_track_length > 0 &&
        static_cast<int>(point3D.track.Length()) < options_.min_track_length) {
      return;
    }

    size_t& num_observations = point3D_num_observations_[point3D_id];

    // Is 3D point already fully contained in the problem? I.e. its entire
    // track is contained in `variable_image_ids`, `constant_image_ids`,
    // `constant_x_image_ids`.
    if (num_observations == point3D.track.Length()) {
      return;
    }

    for (const auto& track_el : point3D.track.Elements()) {
      // Skip observations that were already added in `FillImages`.
      if (config_.HasImage(track_el.image_id)) {
        continue;
      }

      num_observations += 1;

      Image& image = reconstruction.Image(track_el.image_id);
      Camera& camera = *image.CameraPtr();
      const Point2D& point2D = image.Point2D(track_el.point2D_idx);

      if (image.IsRefInFrame()) {
        Rigid3d& cam_from_world = image.FramePtr()->RigFromWorld();

        problem_->AddResidualBlock(
            CreateCameraCostFunction<ReprojErrorConstantPoseCostFunctor>(
                camera.model_id, point2D.xy, cam_from_world),
            loss_function_.get(),
            point3D.xyz.data(),
            camera.params.data());
      } else {
        Rigid3d& cam_from_rig = image.FramePtr()->RigPtr()->SensorFromRig(
            image.CameraPtr()->SensorId());
        Rigid3d& rig_from_world = image.FramePtr()->RigFromWorld();

        problem_->AddResidualBlock(
            CreateCameraCostFunction<ReprojErrorConstantPoseCostFunctor>(
                camera.model_id, point2D.xy, cam_from_rig * rig_from_world),
            loss_function_.get(),
            point3D.xyz.data(),
            camera.params.data());
      }

      // Do not optimize intrinsics if th corresponding images
      // were not included explicitly in the config.
      if (parameterized_camera_ids_.insert(image.CameraId()).second) {
        config_.SetConstantCamIntrinsics(image.CameraId());
      }
    }
  }

 private:
  std::shared_ptr<ceres::Problem> problem_;
  std::unique_ptr<ceres::LossFunction> loss_function_;
  std::unique_ptr<ceres::LossFunction> camera_prior_loss_function_;

  std::set<camera_t> parameterized_camera_ids_;
  std::set<image_t> parameterized_image_ids_;
  FlatHashMap<point3D_t, size_t> point3D_num_observations_;
};

class PosePriorBundleAdjuster : public CeresBundleAdjuster {
 public:
  PosePriorBundleAdjuster(const BundleAdjustmentOptions& options,
                          const PosePriorBundleAdjustmentOptions& prior_options,
                          const BundleAdjustmentConfig& config,
                          std::vector<PosePrior> pose_priors,
                          Reconstruction& reconstruction)
      : CeresBundleAdjuster(options, config), reconstruction_(reconstruction) {
    VLOG(2) << "Creating Ceres pose prior bundle adjuster";

    THROW_CHECK(prior_options.Check());

    pose_priors = FilterPosePriorsInConfig(std::move(pose_priors), config_);
    SetPosePriorPositionCovariances(
        Eigen::Vector3d::Constant(prior_options.prior_position_fallback_stddev),
        /*overwrite=*/false,
        pose_priors);

    LOG_IF(WARNING,
           pose_priors.size() >= 3 && options_.refine_rig_from_world &&
               options_.constant_rig_from_world_rotation)
        << "Position priors require variable rig_from_world rotations; "
           "ignoring position priors.";
    const bool use_prior_position =
        pose_priors.size() >= 3 &&
        HasVariableRigFromWorldPose(options_, config_, reconstruction_) &&
        AlignReconstruction(prior_options.alignment_ransac_options,
                            pose_priors,
                            reconstruction_);

    if (use_prior_position) {
      // Center the reconstruction while constructing residuals to avoid
      // numerical instability at large metric coordinate offsets (e.g. UTM);
      // RestoreMetricGuard restores metric coordinates before returning.
      normalized_from_metric_ = reconstruction_.Normalize(/*fixed_scale=*/true);
    }
    const RestoreMetricGuard restore_guard{reconstruction_,
                                           normalized_from_metric_};

    // WARNING: Do not move this above the reconstruction normalization.
    default_bundle_adjuster_ = std::make_unique<DefaultBundleAdjuster>(
        options_, config_, reconstruction);

    if (use_prior_position) {
      prior_loss_function_ = CreateCeresLossFunction(
          prior_options.ceres->prior_position_loss_function_type,
          prior_options.ceres->prior_position_loss_scale);

      // Only consider parameterized images for pose priors. Notice that some
      // images may be configured to be included in the BA problem but have no
      // reprojection constraints, etc.
      const std::set<image_t>& parameterized_image_ids =
          default_bundle_adjuster_->ParameterizedImageIds();
      for (const auto& pose_prior : pose_priors) {
        if (parameterized_image_ids.count(pose_prior.corr_data_id.id) > 0) {
          AddImagePosePriorToProblem(
              pose_prior.corr_data_id.id, pose_prior, reconstruction);
        }
      }
    }
  }

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    std::shared_ptr<ceres::Problem> problem =
        default_bundle_adjuster_->Problem();
    if (problem->NumResiduals() == 0) {
      return std::make_shared<BundleAdjustmentSummary>();
    }

    if (normalized_from_metric_.has_value()) {
      reconstruction_.Transform(*normalized_from_metric_);
    }
    const RestoreMetricGuard restore_guard{reconstruction_,
                                           normalized_from_metric_};

    ceres::Solver::Summary ceres_summary =
        SolveWithGpuFallback(options_, config_, problem.get());

    if (options_.print_summary || VLOG_IS_ON(1)) {
      PrintSolverSummary(ceres_summary, "Pose Prior Bundle adjustment report");
    }

    return CreateSummaryAndLogFailure(std::move(ceres_summary),
                                      "Pose prior bundle adjustment");
  }

  std::shared_ptr<ceres::Problem>& Problem() override {
    return default_bundle_adjuster_->Problem();
  }

  std::optional<Sim3d> NormalizedFromMetric() const override {
    return normalized_from_metric_;
  }

  void AddImagePosePriorToProblem(image_t image_id,
                                  const PosePrior& pose_prior,
                                  Reconstruction& reconstruction) {
    Image& image = reconstruction.Image(image_id);

    const bool constant_sensor_from_rig =
        image.IsRefInFrame() || !options_.refine_sensor_from_rig ||
        config_.HasConstantSensorFromRigPose(image.CameraPtr()->SensorId());
    const bool constant_rig_from_world =
        !options_.refine_rig_from_world ||
        config_.HasConstantRigFromWorldPose(image.FrameId());
    if (constant_sensor_from_rig && constant_rig_from_world) {
      return;
    }

    ceres::Problem& problem = *default_bundle_adjuster_->Problem();
    Frame& frame = *image.FramePtr();

    Rigid3d& rig_from_world = frame.RigFromWorld();

    if (image.IsRefInFrame()) {
      problem.AddResidualBlock(
          CreatePositionPriorCostFunction<AbsolutePosePositionPriorCostFunctor>(
              pose_prior, *normalized_from_metric_),
          prior_loss_function_.get(),
          rig_from_world.params.data());
    } else {
      Rigid3d& cam_from_rig =
          frame.RigPtr()->SensorFromRig(image.CameraPtr()->SensorId());
      problem.AddResidualBlock(CreatePositionPriorCostFunction<
                                   AbsoluteRigPosePositionPriorCostFunctor>(
                                   pose_prior, *normalized_from_metric_),
                               prior_loss_function_.get(),
                               cam_from_rig.params.data(),
                               rig_from_world.params.data());
      // Reprojection residuals may omit constant poses, so the prior can add
      // their parameter blocks after the default parameterization pass.
      if (constant_sensor_from_rig) {
        problem.SetParameterBlockConstant(cam_from_rig.params.data());
      }
    }
    if (constant_rig_from_world) {
      problem.SetParameterBlockConstant(rig_from_world.params.data());
    }
  }

 private:
  Reconstruction& reconstruction_;

  std::unique_ptr<DefaultBundleAdjuster> default_bundle_adjuster_;
  std::unique_ptr<ceres::LossFunction> prior_loss_function_;

  std::optional<Sim3d> normalized_from_metric_;
};

}  // namespace

std::unique_ptr<CeresBundleAdjuster> CreateDefaultCeresBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction) {
  return std::make_unique<DefaultBundleAdjuster>(
      options, config, reconstruction);
}

std::unique_ptr<CeresBundleAdjuster> CreatePosePriorCeresBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const PosePriorBundleAdjustmentOptions& prior_options,
    const BundleAdjustmentConfig& config,
    std::vector<PosePrior> pose_priors,
    Reconstruction& reconstruction) {
  return std::make_unique<PosePriorBundleAdjuster>(
      options, prior_options, config, std::move(pose_priors), reconstruction);
}

void PrintSolverSummary(const ceres::Solver::Summary& summary,
                        const std::string& header) {
  if (VLOG_IS_ON(3)) {
    LOG(INFO) << summary.FullReport();
  }

  std::ostringstream log;
  log << header << '\n';
  log << std::right << std::setw(16) << "Residuals : ";
  log << std::left << summary.num_residuals_reduced << '\n';

  log << std::right << std::setw(16) << "Parameters : ";
  log << std::left << summary.num_effective_parameters_reduced << '\n';

  log << std::right << std::setw(16) << "Iterations : ";
  log << std::left
      << summary.num_successful_steps + summary.num_unsuccessful_steps << '\n';

  log << std::right << std::setw(16) << "Time : ";
  log << std::left << summary.total_time_in_seconds << " [s]\n";

  log << std::right << std::setw(16) << "Initial cost : ";
  log << std::right << std::setprecision(6)
      << std::sqrt(summary.initial_cost / summary.num_residuals_reduced)
      << " [px]\n";

  log << std::right << std::setw(16) << "Final cost : ";
  log << std::right << std::setprecision(6)
      << std::sqrt(summary.final_cost / summary.num_residuals_reduced)
      << " [px]\n";

  log << std::right << std::setw(16) << "Termination : ";
  log << std::right << ceres::TerminationTypeToString(summary.termination_type)
      << "\n\n";
  LOG(INFO) << log.str();
}

}  // namespace colmap
