// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_ceres.h"

#include "colmap/estimators/alignment.h"
#include "colmap/estimators/ceres_loss_function.h"
#include "colmap/estimators/cost_functions/bounds.h"
#include "colmap/estimators/cost_functions/camera_prior.h"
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
#include <atomic>
#include <cmath>
#include <iomanip>

#include <Eigen/Cholesky>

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
  summary->num_reprojection_observations = summary->num_residuals / 2;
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
  } else {
    custom_solver_options.num_threads =
        GetEffectiveNumThreads(custom_solver_options.num_threads);
  }

  std::string solver_error;
  THROW_CHECK(custom_solver_options.IsValid(&solver_error)) << solver_error;
  return custom_solver_options;
}

bool CeresBundleAdjustmentOptions::Check() const {
  CHECK_OPTION(IsValidCeresLossFunction(
      loss_function_type, loss_function_scale, loss_function_weight));
  CHECK_OPTION_GT(prior_position_loss_scale, 0);
  CHECK_OPTION(IsValidCeresLossFunction(prior_position_loss_function_type,
                                        prior_position_loss_scale));
  CHECK_OPTION_LT(max_num_images_direct_dense_cpu_solver,
                  max_num_images_direct_sparse_cpu_solver);
  CHECK_OPTION_LT(max_num_images_direct_dense_gpu_solver,
                  max_num_images_direct_sparse_gpu_solver);
  return true;
}

namespace {

// Builds the per-parameter constant mask for a camera under BA options.
std::vector<bool> BuildCameraConstMask(const BundleAdjustmentOptions& options,
                                       const Camera& camera) {
  std::vector<bool> is_const(camera.params.size(), false);
  const auto mark_const = [&is_const](span<const size_t> idxs) {
    for (const size_t idx : idxs) {
      is_const[idx] = true;
    }
  };
  // Metadata parameters (e.g. the (w, h) image dimensions of spherical
  // models) are sensor properties and are never optimized.
  mark_const(camera.MetaDataParamsIdxs());
  if (!options.refine_focal_length) {
    mark_const(camera.FocalLengthIdxs());
  }
  if (!options.refine_principal_point) {
    mark_const(camera.PrincipalPointIdxs());
  }
  if (!options.refine_extra_params) {
    mark_const(camera.ExtraParamsIdxs());
  }
  return is_const;
}

// Clamps refined camera parameters into validated bounds, freezing any
// parameter whose feasible interval is a singleton (lower == upper).
void ClampAndFreezeCameraParamBounds(const CameraParamBounds& bounds,
                                     Camera& camera,
                                     std::vector<bool>& is_const) {
  for (size_t idx = 0; idx < camera.params.size(); ++idx) {
    if (is_const[idx]) {
      continue;
    }
    camera.params[idx] =
        std::clamp(camera.params[idx], bounds.lower[idx], bounds.upper[idx]);
    if (bounds.lower[idx] == bounds.upper[idx]) {
      is_const[idx] = true;
    }
  }
}

// Adds a Gaussian (L2) prior residual block on the variable extra parameters of
// a perspective camera, returning the residual block ID (or nullptr if none was
// added).
ceres::ResidualBlockId AddCameraExtraParamsPrior(
    const BundleAdjustmentOptions& options,
    Camera& camera,
    const std::vector<bool>& is_const,
    const CameraParamBounds* bounds,
    ceres::Problem& problem) {
  if (!options.refine_extra_params ||
      options.camera_prior.extra_params_weight <= 0) {
    return nullptr;
  }
  ceres::CostFunction* prior_cost = CreateCameraExtraParamsPriorCostFunction(
      camera.model_id,
      camera.width,
      camera.height,
      camera.MeanFocalLength(),
      options.camera_prior.extra_params_weight,
      is_const,
      bounds);
  if (prior_cost == nullptr) {
    return nullptr;
  }
  return problem.AddResidualBlock(
      prior_cost, /*loss_function=*/nullptr, camera.params.data());
}

// Counts active (reduced) residuals across non-reprojection residual blocks
// (camera priors, bound buffers, pose priors) — matching Ceres's
// num_residuals_reduced exclusion of blocks whose parameter blocks are all
// constant.
int CountActiveNonReprojectionResiduals(
    const ceres::Problem& problem,
    const std::vector<ceres::ResidualBlockId>& blocks) {
  int num_active = 0;
  std::vector<double*> param_blocks;
  for (const ceres::ResidualBlockId block_id : blocks) {
    param_blocks.clear();
    problem.GetParameterBlocksForResidualBlock(block_id, &param_blocks);
    const bool has_variable_block =
        std::any_of(param_blocks.begin(),
                    param_blocks.end(),
                    [&problem](const double* param_block) {
                      return !problem.IsParameterBlockConstant(param_block);
                    });
    if (has_variable_block) {
      num_active +=
          problem.GetCostFunctionForResidualBlock(block_id)->num_residuals();
    }
  }
  return num_active;
}

void ApplyCameraParamBounds(
    const Camera& camera,
    const CameraParamBounds& bounds,
    const std::vector<bool>& is_const,
    double* camera_params_data,
    ceres::Problem& problem,
    std::vector<ceres::ResidualBlockId>& non_reprojection_residual_blocks) {
  for (size_t idx = 0; idx < camera.params.size(); ++idx) {
    if (is_const[idx]) {
      continue;
    }
    if (std::isfinite(bounds.lower[idx])) {
      problem.SetParameterLowerBound(
          camera_params_data, static_cast<int>(idx), bounds.lower[idx]);
    }
    if (std::isfinite(bounds.upper[idx])) {
      problem.SetParameterUpperBound(
          camera_params_data, static_cast<int>(idx), bounds.upper[idx]);
    }
  }
  if (ceres::CostFunction* buffer_cost =
          CameraParamBoundsBufferCostFunction::Create(
              camera.model_id, camera.width, camera.height, bounds, is_const);
      buffer_cost != nullptr) {
    non_reprojection_residual_blocks.push_back(problem.AddResidualBlock(
        buffer_cost, /*loss_function=*/nullptr, camera_params_data));
  }
}

void ParameterizeCameras(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    const std::set<camera_t>& camera_ids,
    Reconstruction& reconstruction,
    ceres::Problem& problem,
    std::vector<ceres::ResidualBlockId>& non_reprojection_residual_blocks) {
  const bool constant_camera = !options.refine_focal_length &&
                               !options.refine_principal_point &&
                               !options.refine_extra_params;

  for (const camera_t camera_id : camera_ids) {
    Camera& camera = reconstruction.Camera(camera_id);

    if (constant_camera || config.HasConstantCamIntrinsics(camera_id)) {
      problem.SetParameterBlockConstant(camera.params.data());
      continue;
    }

    std::vector<bool> is_const = BuildCameraConstMask(options, camera);
    std::optional<CameraParamBounds> bounds;
    if (ShouldBoundCameraParams(options.camera_bounds.mode, camera.model_id)) {
      bounds = camera.ParamsBounds(options.camera_bounds.min_focal_length_ratio,
                                   options.camera_bounds.max_focal_length_ratio,
                                   options.camera_bounds.max_extra_param);
      ClampAndFreezeCameraParamBounds(*bounds, camera, is_const);
    }

    std::vector<int> const_camera_params;
    const_camera_params.reserve(camera.params.size());
    for (size_t idx = 0; idx < camera.params.size(); ++idx) {
      if (is_const[idx]) {
        const_camera_params.push_back(static_cast<int>(idx));
      }
    }

    if (const_camera_params.size() == camera.params.size()) {
      problem.SetParameterBlockConstant(camera.params.data());
      continue;
    }
    if (!const_camera_params.empty()) {
      SetManifold(
          &problem,
          camera.params.data(),
          CreateSubsetManifold(camera.params.size(), const_camera_params));
    }

    if (bounds.has_value()) {
      ApplyCameraParamBounds(camera,
                             *bounds,
                             is_const,
                             camera.params.data(),
                             problem,
                             non_reprojection_residual_blocks);
    }

    if (const ceres::ResidualBlockId prior_block =
            AddCameraExtraParamsPrior(options,
                                      camera,
                                      is_const,
                                      bounds.has_value() ? &(*bounds) : nullptr,
                                      problem);
        prior_block != nullptr) {
      non_reprojection_residual_blocks.push_back(prior_block);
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

void CheckImageConsistency(const image_t image_id,
                           const Reconstruction& reconstruction) {
  THROW_CHECK(reconstruction.ExistsImage(image_id));
  const Image& image = reconstruction.Image(image_id);
  THROW_CHECK(reconstruction.ExistsCamera(image.CameraId()));
  const Camera* camera_ptr = image.CameraPtr();
  THROW_CHECK_EQ(camera_ptr, &reconstruction.Camera(image.CameraId()));
  THROW_CHECK(camera_ptr->VerifyParams());
  THROW_CHECK(reconstruction.ExistsFrame(image.FrameId()));
  const Frame* frame_ptr = image.FramePtr();
  THROW_CHECK_EQ(frame_ptr, &reconstruction.Frame(image.FrameId()));
  THROW_CHECK(reconstruction.ExistsRig(frame_ptr->RigId()));
  const Rig* rig_ptr = frame_ptr->RigPtr();
  THROW_CHECK_EQ(rig_ptr, &reconstruction.Rig(frame_ptr->RigId()));
  THROW_CHECK(frame_ptr->HasDataId(image.DataId()));
  THROW_CHECK(rig_ptr->HasSensor(camera_ptr->SensorId()));
  THROW_CHECK(frame_ptr->HasPose());
}

// Checks that the 2D point in the image refers back to the given 3D point.
void CheckTrackElementConsistency(const Image& image,
                                  const point2D_t point2D_idx,
                                  const point3D_t point3D_id) {
  THROW_CHECK_LT(point2D_idx, image.NumPoints2D());
  THROW_CHECK_EQ(image.Point2D(point2D_idx).point3D_id, point3D_id);
}

void ParameterizePoints(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    const FlatHashMap<point3D_t, size_t>& point3D_num_observations,
    Reconstruction& reconstruction,
    ceres::Problem& problem) {
  for (const auto& [point3D_id, num_observations] : point3D_num_observations) {
    Point3D& point3D = reconstruction.Point3D(point3D_id);
    THROW_CHECK_LE(num_observations, point3D.track.Length());
    // Points reached only via configured images become variable if their
    // observation count matches the track length. Verify the full track, as
    // stale point2D -> point3D references could otherwise match the count.
    // Variable and constant points were already verified in AddPointToProblem.
    if (point3D.track.Length() == num_observations &&
        !config.HasVariablePoint(point3D_id) &&
        !config.HasConstantPoint(point3D_id)) {
      for (const auto& track_el : point3D.track.Elements()) {
        THROW_CHECK(config.HasImage(track_el.image_id));
        CheckTrackElementConsistency(reconstruction.Image(track_el.image_id),
                                     track_el.point2D_idx,
                                     point3D_id);
      }
    }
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
  reconstruction.SetHasMetricScale(true);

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
                        Reconstruction& reconstruction,
                        const BundleAdjustmentPriors& priors)
      : CeresBundleAdjuster(options, config),
        reconstruction_(reconstruction),
        loss_function_(
            CreateCeresLossFunction(options_.ceres->loss_function_type,
                                    options_.ceres->loss_function_scale,
                                    options_.ceres->loss_function_weight)) {
    VLOG(2) << "Creating Ceres bundle adjuster";

    ceres::Problem::Options problem_options;
    problem_options.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    problem_ = std::make_shared<ceres::Problem>(problem_options);

    // Validate consistency only for images and tracks touched by this BA
    // problem, avoiding an O(N) full-reconstruction scan on every local BA.
    // Tracks are fully verified for variable/constant points (in
    // AddPointToProblem) and for points that become variable through
    // configured images (in ParameterizePoints). Constant points reached only
    // through configured images are checked by observation count only.
    for (const image_t image_id : config_.Images()) {
      CheckImageConsistency(image_id, reconstruction_);
    }

    const std::vector<PosePrior> active_pose_priors =
        AlignToPosePositionPriors(priors.pose_priors);
    if (!active_pose_priors.empty()) {
      // Center the reconstruction while constructing residuals to avoid
      // numerical instability at large metric coordinate offsets (e.g. UTM);
      // RestoreMetricGuard restores metric coordinates before returning.
      normalized_from_metric_ = reconstruction_.Normalize(/*fixed_scale=*/true);
    }
    const RestoreMetricGuard restore_guard{reconstruction_,
                                           normalized_from_metric_};

    // Set up problem.
    // Warning: AddPointToProblem assumes that AddImageToProblem is called
    // first. Do not change order of instructions!
    for (const image_t image_id : config_.Images()) {
      AddImageToProblem(image_id);
    }
    for (const auto point3D_id : config_.VariablePoints()) {
      AddPointToProblem(point3D_id);
    }
    for (const auto point3D_id : config_.ConstantPoints()) {
      AddPointToProblem(point3D_id);
    }

    AddPosePositionPriorsToProblem(active_pose_priors);

    // Parameterize rigs/frames and points first so all track and pose
    // consistency checks complete before ParameterizeCameras clamps any camera
    // parameters in place.
    ParameterizeRigsAndFrames(options_,
                              config_,
                              parameterized_image_ids_,
                              reconstruction_,
                              *problem_);
    ParameterizePoints(options_,
                       config_,
                       point3D_num_observations_,
                       reconstruction_,
                       *problem_);
    ParameterizeCameras(options_,
                        config_,
                        parameterized_camera_ids_,
                        reconstruction_,
                        *problem_,
                        non_reprojection_residual_blocks_);
  }

  std::shared_ptr<BundleAdjustmentSummary> Solve() override {
    if (problem_->NumResiduals() == 0) {
      return std::make_shared<BundleAdjustmentSummary>();
    }

    if (normalized_from_metric_.has_value()) {
      reconstruction_.Transform(*normalized_from_metric_);
    }
    const RestoreMetricGuard restore_guard{reconstruction_,
                                           normalized_from_metric_};

    ceres::Solver::Summary ceres_summary =
        SolveWithGpuFallback(options_, config_, problem_.get());

    if (options_.print_summary || VLOG_IS_ON(1)) {
      PrintSolverSummary(ceres_summary, "Bundle adjustment report");
    }

    auto summary = CreateSummaryAndLogFailure(std::move(ceres_summary),
                                              "Bundle adjustment");
    const int num_active_non_reproj = CountActiveNonReprojectionResiduals(
        *problem_, non_reprojection_residual_blocks_);
    summary->num_reprojection_observations =
        std::max(0, (summary->num_residuals - num_active_non_reproj) / 2);
    return summary;
  }

  std::shared_ptr<ceres::Problem>& Problem() override { return problem_; }

  std::optional<Sim3d> NormalizedFromMetric() const override {
    return normalized_from_metric_;
  }

 private:
  void AddImageToProblem(const image_t image_id) {
    Image& image = reconstruction_.Image(image_id);

    if (image.IsRefInFrame()) {
      AddImageWithTrivialFrame(image);
    } else {
      AddImageWithNonTrivialFrame(image);
    }
  }

  void AddImageWithTrivialFrame(Image& image) {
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
          FindPoint3DInProblem(point2D, reconstruction_, config_, options_);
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

  void AddImageWithNonTrivialFrame(Image& image) {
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
          FindPoint3DInProblem(point2D, reconstruction_, config_, options_);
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

  void AddPointToProblem(const point3D_t point3D_id) {
    THROW_CHECK(!config_.IsIgnoredPoint(point3D_id));
    Point3D& point3D = reconstruction_.Point3D(point3D_id);

    // Skip points with track length below minimum.
    if (options_.min_track_length > 0 &&
        static_cast<int>(point3D.track.Length()) < options_.min_track_length) {
      return;
    }

    size_t& num_observations = point3D_num_observations_[point3D_id];
    const size_t num_config_observations_added = num_observations;
    size_t num_config_track_elements = 0;

    for (const auto& track_el : point3D.track.Elements()) {
      // Observations in configured images were already added in
      // `AddImageToProblem`; still validate their track consistency.
      if (config_.HasImage(track_el.image_id)) {
        CheckTrackElementConsistency(reconstruction_.Image(track_el.image_id),
                                     track_el.point2D_idx,
                                     point3D_id);
        num_config_track_elements += 1;
        continue;
      }

      num_observations += 1;

      if (validated_external_image_ids_.insert(track_el.image_id).second) {
        CheckImageConsistency(track_el.image_id, reconstruction_);
      }
      Image& image = reconstruction_.Image(track_el.image_id);
      CheckTrackElementConsistency(image, track_el.point2D_idx, point3D_id);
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

    THROW_CHECK_EQ(num_config_observations_added, num_config_track_elements);
  }

  // Aligns the reconstruction to the position priors and returns the priors to
  // add to the problem, or none if the priors are disabled or not usable.
  std::vector<PosePrior> AlignToPosePositionPriors(
      std::vector<PosePrior> pose_priors) {
    if (!options_.pose_prior.use_position) {
      return {};
    }

    // Convert WGS84 priors to ENU before filtering so that the ENU origin does
    // not depend on which subset of images is optimized.
    ConvertPosePriorsToENU(pose_priors);
    pose_priors = FilterPosePriorsInConfig(std::move(pose_priors), config_);
    SetPosePriorPositionCovariances(
        options_.pose_prior.position_stddev,
        options_.pose_prior.overwrite_position_covariance,
        pose_priors);
    if (pose_priors.size() < 3) {
      return {};
    }

    if (!HasVariableRigFromWorldPose(options_, config_, reconstruction_)) {
      LOG_IF(WARNING,
             options_.refine_rig_from_world &&
                 options_.constant_rig_from_world_rotation)
          << "Position priors require variable rig_from_world rotations; "
             "ignoring position priors.";
      return {};
    }

    if (!AlignReconstruction(options_.pose_prior.position_alignment_ransac,
                             pose_priors,
                             reconstruction_)) {
      return {};
    }

    return pose_priors;
  }

  void AddPosePositionPriorsToProblem(
      const std::vector<PosePrior>& active_pose_priors) {
    if (active_pose_priors.empty()) {
      return;
    }

    prior_position_loss_function_ = CreateCeresLossFunction(
        options_.ceres->prior_position_loss_function_type,
        options_.ceres->prior_position_loss_scale);

    for (const auto& pose_prior : active_pose_priors) {
      Image& image = reconstruction_.Image(pose_prior.corr_data_id.id);
      const bool constant_sensor_from_rig =
          image.IsRefInFrame() || !options_.refine_sensor_from_rig ||
          config_.HasConstantSensorFromRigPose(image.CameraPtr()->SensorId());
      const bool constant_rig_from_world =
          !options_.refine_rig_from_world ||
          config_.HasConstantRigFromWorldPose(image.FrameId());
      if (constant_sensor_from_rig && constant_rig_from_world) {
        continue;
      }

      Frame& frame = *image.FramePtr();
      Rigid3d& rig_from_world = frame.RigFromWorld();

      if (image.IsRefInFrame()) {
        non_reprojection_residual_blocks_.push_back(problem_->AddResidualBlock(
            CreatePositionPriorCostFunction<
                AbsolutePosePositionPriorCostFunctor>(pose_prior,
                                                      *normalized_from_metric_),
            prior_position_loss_function_.get(),
            rig_from_world.params.data()));
      } else {
        Rigid3d& cam_from_rig =
            frame.RigPtr()->SensorFromRig(image.CameraPtr()->SensorId());
        non_reprojection_residual_blocks_.push_back(problem_->AddResidualBlock(
            CreatePositionPriorCostFunction<
                AbsoluteRigPosePositionPriorCostFunctor>(
                pose_prior, *normalized_from_metric_),
            prior_position_loss_function_.get(),
            cam_from_rig.params.data(),
            rig_from_world.params.data()));
      }
      // Parameterize the poses of images without reprojection residuals.
      parameterized_image_ids_.insert(pose_prior.corr_data_id.id);
    }
  }

  Reconstruction& reconstruction_;
  std::optional<Sim3d> normalized_from_metric_;
  std::shared_ptr<ceres::Problem> problem_;
  std::unique_ptr<ceres::LossFunction> loss_function_;
  std::unique_ptr<ceres::LossFunction> prior_position_loss_function_;

  std::set<camera_t> parameterized_camera_ids_;
  std::set<image_t> parameterized_image_ids_;
  FlatHashMap<point3D_t, size_t> point3D_num_observations_;
  FlatHashSet<image_t> validated_external_image_ids_;
  std::vector<ceres::ResidualBlockId> non_reprojection_residual_blocks_;
};

}  // namespace

std::unique_ptr<CeresBundleAdjuster> CreateDefaultCeresBundleAdjuster(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    Reconstruction& reconstruction,
    const BundleAdjustmentPriors& priors) {
  return std::make_unique<DefaultBundleAdjuster>(
      options, config, reconstruction, priors);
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

void OptimizePoints3DWithFixedCameras(const std::vector<point3D_t>& point3D_ids,
                                      const BundleAdjustmentOptions& options,
                                      const int num_threads,
                                      Reconstruction& reconstruction) {
  if (!options.refine_points3D || point3D_ids.empty()) {
    return;
  }

  struct CachedImage {
    Eigen::Matrix3d R;
    Eigen::Vector3d t;
    const Image* image;
    const Camera* camera;
    double equirect_width;
  };

  const auto& reg_image_ids = reconstruction.RegImageIds();
  FlatHashMap<image_t, CachedImage> cached_images;
  cached_images.reserve(reg_image_ids.size());
  for (const image_t image_id : reg_image_ids) {
    const Image& image = reconstruction.Image(image_id);
    const Rigid3d cam_from_world = image.CamFromWorld();
    const Camera* camera = image.CameraPtr();
    const double equirect_width =
        (camera->model_id == CameraModelId::kEquirectangular &&
         !camera->params.empty())
            ? camera->params[0]
            : 0.0;
    cached_images.emplace(
        image_id,
        CachedImage{cam_from_world.rotation().toRotationMatrix(),
                    cam_from_world.translation(),
                    &image,
                    camera,
                    equirect_width});
  }

  std::unique_ptr<ceres::LossFunction> loss_function;
  if (options.ceres) {
    loss_function =
        CreateCeresLossFunction(options.ceres->loss_function_type,
                                options.ceres->loss_function_scale,
                                options.ceres->loss_function_weight);
  }
  const ceres::LossFunction* loss_fn_ptr = loss_function.get();

  const int max_num_iterations = std::min(
      options.ceres ? options.ceres->solver_options.max_num_iterations : 50,
      50);
  const int min_track_length = options.min_track_length;
  std::atomic<bool> stopped(false);

  auto optimize_chunk = [&](const size_t begin, const size_t end) {
    struct Obs {
      const CachedImage* img;
      Eigen::Vector2d xy;
    };
    std::vector<Obs> obs_list;
    obs_list.reserve(32);

    for (size_t idx = begin; idx < end; ++idx) {
      if (stopped.load(std::memory_order_relaxed)) {
        return;
      }
      if (options.check_if_stopped && (idx & 63) == 0 &&
          options.check_if_stopped()) {
        stopped.store(true, std::memory_order_relaxed);
        return;
      }

      Point3D& point3D = reconstruction.Point3D(point3D_ids[idx]);
      const auto& track_elements = point3D.track.Elements();
      if (track_elements.size() < 2 ||
          (min_track_length > 0 &&
           static_cast<int>(track_elements.size()) < min_track_length)) {
        continue;
      }

      obs_list.clear();
      for (const auto& track_el : track_elements) {
        const auto it = cached_images.find(track_el.image_id);
        if (it == cached_images.end()) {
          continue;
        }
        obs_list.push_back(
            {&it->second, it->second.image->Point2D(track_el.point2D_idx).xy});
      }
      if (obs_list.size() < 2) {
        continue;
      }

      auto eval_normal_eq = [&](const Eigen::Vector3d& x,
                                double& cost,
                                Eigen::Matrix3d& H,
                                Eigen::Vector3d& g,
                                size_t& num_valid) {
        cost = 0.0;
        H.setZero();
        g.setZero();
        num_valid = 0;
        for (const Obs& obs : obs_list) {
          const Eigen::Vector3d p_cam = obs.img->R * x + obs.img->t;
          Eigen::Matrix2x3d J_uvw;
          const auto proj = obs.img->camera->ImgFromCamWithJac(p_cam, &J_uvw);
          if (!proj.has_value()) {
            continue;
          }
          ++num_valid;
          Eigen::Vector2d r = *proj - obs.xy;
          if (obs.img->equirect_width > 0.0) {
            const double w = obs.img->equirect_width;
            r[0] -= std::floor(r[0] / w + 0.5) * w;
          }
          const double sq_norm = r.squaredNorm();
          const Eigen::Matrix2x3d J = J_uvw * obs.img->R;
          if (loss_fn_ptr != nullptr) {
            double rho[3];
            loss_fn_ptr->Evaluate(sq_norm, rho);
            cost += 0.5 * rho[0];
            const double weight = std::max(rho[1], 0.0);
            H.noalias() += weight * (J.transpose() * J);
            g.noalias() += weight * (J.transpose() * r);
          } else {
            cost += 0.5 * sq_norm;
            H.noalias() += J.transpose() * J;
            g.noalias() += J.transpose() * r;
          }
        }
      };

      auto eval_cost = [&](const Eigen::Vector3d& x,
                           size_t& num_valid) -> double {
        double cost = 0.0;
        num_valid = 0;
        for (const Obs& obs : obs_list) {
          const Eigen::Vector3d p_cam = obs.img->R * x + obs.img->t;
          const auto proj = obs.img->camera->ImgFromCam(p_cam);
          if (!proj.has_value()) {
            continue;
          }
          ++num_valid;
          Eigen::Vector2d r = *proj - obs.xy;
          if (obs.img->equirect_width > 0.0) {
            const double w = obs.img->equirect_width;
            r[0] -= std::floor(r[0] / w + 0.5) * w;
          }
          const double sq_norm = r.squaredNorm();
          if (loss_fn_ptr != nullptr) {
            double rho[3];
            loss_fn_ptr->Evaluate(sq_norm, rho);
            cost += 0.5 * rho[0];
          } else {
            cost += 0.5 * sq_norm;
          }
        }
        return cost;
      };

      Eigen::Vector3d x = point3D.xyz;
      double cost = 0.0;
      Eigen::Matrix3d H;
      Eigen::Vector3d g;
      size_t num_valid = 0;
      eval_normal_eq(x, cost, H, g, num_valid);
      if (num_valid < 2 || !std::isfinite(cost)) {
        continue;
      }

      double lambda = 1e-4;
      double nu = 2.0;
      for (int iter = 0; iter < max_num_iterations; ++iter) {
        if (g.lpNorm<Eigen::Infinity>() < 1e-8) {
          break;
        }
        Eigen::Matrix3d H_damped = H;
        for (int d = 0; d < 3; ++d) {
          H_damped(d, d) += lambda * std::max(H(d, d), 1e-6);
        }
        const Eigen::LDLT<Eigen::Matrix3d> ldlt(H_damped);
        if (ldlt.info() != Eigen::Success) {
          lambda *= nu;
          nu *= 2.0;
          if (lambda > 1e10) {
            break;
          }
          continue;
        }
        const Eigen::Vector3d dx = ldlt.solve(-g);
        if (!dx.allFinite()) {
          lambda *= nu;
          nu *= 2.0;
          if (lambda > 1e10) {
            break;
          }
          continue;
        }
        if (dx.squaredNorm() < 1e-16) {
          break;
        }

        const Eigen::Vector3d x_new = x + dx;
        size_t num_valid_new = 0;
        const double cost_new = eval_cost(x_new, num_valid_new);
        if (num_valid_new >= num_valid && cost_new < cost) {
          const double rel_change = (cost - cost_new) / std::max(cost, 1e-12);
          x = x_new;
          cost = cost_new;
          num_valid = num_valid_new;
          lambda = std::max(lambda * 0.33, 1e-9);
          nu = 2.0;
          if (rel_change < 1e-9) {
            break;
          }
          if (iter + 1 < max_num_iterations) {
            eval_normal_eq(x, cost, H, g, num_valid);
          }
        } else {
          lambda *= nu;
          nu *= 2.0;
          if (lambda > 1e10) {
            break;
          }
        }
      }

      point3D.xyz = x;
    }
  };

  const int eff_num_threads = GetEffectiveNumThreads(num_threads);
  constexpr size_t kMinPointsForParallel = 2048;
  if (eff_num_threads <= 1 || point3D_ids.size() < kMinPointsForParallel) {
    optimize_chunk(0, point3D_ids.size());
    return;
  }

  ThreadPool thread_pool(eff_num_threads);
  constexpr size_t kChunkSize = 4096;
  for (size_t begin = 0; begin < point3D_ids.size(); begin += kChunkSize) {
    const size_t end = std::min(begin + kChunkSize, point3D_ids.size());
    thread_pool.AddTask(optimize_chunk, begin, end);
  }
  thread_pool.Wait();
}

}  // namespace colmap
