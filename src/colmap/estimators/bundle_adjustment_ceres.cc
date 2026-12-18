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

#include <ceres/normal_prior.h>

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
  CHECK_OPTION_GT(prior_position_loss_scale, 0);
  CHECK_OPTION(IsValidCeresLossFunction(prior_position_loss_function_type,
                                        prior_position_loss_scale));
  CHECK_OPTION_GT(prior_camera_loss_scale, 0);
  CHECK_OPTION(IsValidCeresLossFunction(prior_camera_loss_function_type,
                                        prior_camera_loss_scale));
  CHECK_OPTION_LT(max_num_images_direct_dense_cpu_solver,
                  max_num_images_direct_sparse_cpu_solver);
  CHECK_OPTION_LT(max_num_images_direct_dense_gpu_solver,
                  max_num_images_direct_sparse_gpu_solver);
  return true;
}

namespace {

template <typename TargetFn, typename InvStddevFn>
ceres::ResidualBlockId AddCameraGroupPrior(const span<const size_t> param_idxs,
                                           const CameraParamBounds* bounds,
                                           const TargetFn& target_fn,
                                           const InvStddevFn& inv_stddev_fn,
                                           ceres::LossFunction* loss_function,
                                           Camera& camera,
                                           ceres::Problem& problem) {
  if (param_idxs.empty()) {
    return nullptr;
  }
  const Eigen::Index num_params =
      static_cast<Eigen::Index>(camera.params.size());
  ceres::Matrix stiffness = ceres::Matrix::Zero(
      static_cast<Eigen::Index>(param_idxs.size()), num_params);
  ceres::Vector prior = ceres::Vector::Zero(num_params);
  Eigen::Index row = 0;
  for (const size_t idx : param_idxs) {
    double target = target_fn(idx);
    if (bounds != nullptr) {
      if (bounds->lower[idx] == bounds->upper[idx]) {
        continue;
      }
      target = std::clamp(target, bounds->lower[idx], bounds->upper[idx]);
    }
    const double inv_stddev = inv_stddev_fn(idx);
    THROW_CHECK(std::isfinite(target));
    THROW_CHECK(std::isfinite(inv_stddev) && inv_stddev > 0.0);
    const Eigen::Index col = static_cast<Eigen::Index>(idx);
    stiffness(row, col) = inv_stddev;
    prior(col) = target;
    ++row;
  }
  if (row == 0) {
    return nullptr;
  }
  return problem.AddResidualBlock(
      new ceres::NormalPrior(stiffness.topRows(row), std::move(prior)),
      loss_function,
      camera.params.data());
}

std::vector<bool> ConstantCameraParamMask(
    const BundleAdjustmentOptions& options, const Camera& camera) {
  std::vector<bool> is_const(camera.params.size(), false);
  const auto mark_const = [&is_const](const span<const size_t> idxs) {
    for (const size_t idx : idxs) {
      is_const[idx] = true;
    }
  };
  // Metadata parameters (e.g. the (w, h) image dimensions of spherical models)
  // are sensor properties and are never optimized.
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

FlatHashMap<camera_t, CameraParamBounds> ComputeAndValidateCameraBounds(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    const std::set<camera_t>& camera_ids,
    const Reconstruction& reconstruction) {
  FlatHashMap<camera_t, CameraParamBounds> camera_bounds;
  const bool constant_camera = !options.refine_focal_length &&
                               !options.refine_principal_point &&
                               !options.refine_extra_params;
  if (!options.camera_bounds.enabled || constant_camera) {
    return camera_bounds;
  }
  camera_bounds.reserve(camera_ids.size());
  for (const camera_t camera_id : camera_ids) {
    if (config.HasConstantCamIntrinsics(camera_id)) {
      continue;
    }
    const Camera& camera = reconstruction.Camera(camera_id);
    CameraParamBounds bounds =
        camera.ParamsBounds(options.camera_bounds.min_focal_length_ratio,
                            options.camera_bounds.max_focal_length_ratio,
                            options.camera_bounds.max_extra_param);
    for (size_t idx = 0; idx < camera.params.size(); ++idx) {
      THROW_CHECK_LE(bounds.lower[idx], bounds.upper[idx])
          << "Infeasible parameter bounds for camera " << camera.camera_id
          << " (" << camera.ModelName() << "), param " << idx << ": ["
          << bounds.lower[idx] << ", " << bounds.upper[idx] << "]";
    }
    camera_bounds.emplace(camera_id, std::move(bounds));
  }
  return camera_bounds;
}

void ParameterizeCameras(
    const BundleAdjustmentOptions& options,
    const BundleAdjustmentConfig& config,
    const std::set<camera_t>& camera_ids,
    const FlatHashMap<camera_t, CameraParamBounds>& camera_bounds,
    Reconstruction& reconstruction,
    ceres::Problem& problem) {
  const bool constant_camera = !options.refine_focal_length &&
                               !options.refine_principal_point &&
                               !options.refine_extra_params;

  for (const camera_t camera_id : camera_ids) {
    Camera& camera = reconstruction.Camera(camera_id);

    if (constant_camera || config.HasConstantCamIntrinsics(camera_id)) {
      problem.SetParameterBlockConstant(camera.params.data());
      continue;
    }

    std::vector<bool> is_const = ConstantCameraParamMask(options, camera);
    const CameraParamBounds* bounds = nullptr;
    if (const auto it = camera_bounds.find(camera_id);
        it != camera_bounds.end()) {
      bounds = &it->second;
      for (size_t idx = 0; idx < camera.params.size(); ++idx) {
        if (is_const[idx]) {
          continue;
        }
        const double lower = bounds->lower[idx];
        const double upper = bounds->upper[idx];
        camera.params[idx] = std::clamp(camera.params[idx], lower, upper);
        if (lower == upper) {
          is_const[idx] = true;
        }
      }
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

    if (bounds != nullptr) {
      for (size_t idx = 0; idx < camera.params.size(); ++idx) {
        if (is_const[idx]) {
          continue;
        }
        if (std::isfinite(bounds->lower[idx])) {
          problem.SetParameterLowerBound(
              camera.params.data(), static_cast<int>(idx), bounds->lower[idx]);
        }
        if (std::isfinite(bounds->upper[idx])) {
          problem.SetParameterUpperBound(
              camera.params.data(), static_cast<int>(idx), bounds->upper[idx]);
        }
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

    // Parameterize rigs/frames and points, validate bounds, and add camera
    // priors before ParameterizeCameras clamps any camera parameters in place
    // so failed validation never leaves cameras partially mutated.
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
    const FlatHashMap<camera_t, CameraParamBounds> camera_bounds =
        ComputeAndValidateCameraBounds(
            options_, config_, parameterized_camera_ids_, reconstruction_);
    AddCameraPriorsToProblem(priors.camera_priors, camera_bounds);
    ParameterizeCameras(options_,
                        config_,
                        parameterized_camera_ids_,
                        camera_bounds,
                        reconstruction_,
                        *problem_);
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
    int num_active_prior_residuals = 0;
    std::vector<double*> param_blocks;
    for (const ceres::ResidualBlockId block_id : prior_residual_blocks_) {
      problem_->GetParameterBlocksForResidualBlock(block_id, &param_blocks);
      const bool has_variable = std::any_of(
          param_blocks.begin(), param_blocks.end(), [&](const double* block) {
            return !problem_->IsParameterBlockConstant(block);
          });
      if (has_variable) {
        num_active_prior_residuals +=
            problem_->GetCostFunctionForResidualBlock(block_id)
                ->num_residuals();
      }
    }
    summary->num_reprojection_observations =
        std::max(0, (summary->num_residuals - num_active_prior_residuals) / 2);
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

      ceres::ResidualBlockId prior_block = nullptr;
      if (image.IsRefInFrame()) {
        prior_block = problem_->AddResidualBlock(
            CreatePositionPriorCostFunction<
                AbsolutePosePositionPriorCostFunctor>(pose_prior,
                                                      *normalized_from_metric_),
            prior_position_loss_function_.get(),
            rig_from_world.params.data());
      } else {
        Rigid3d& cam_from_rig =
            frame.RigPtr()->SensorFromRig(image.CameraPtr()->SensorId());
        prior_block = problem_->AddResidualBlock(
            CreatePositionPriorCostFunction<
                AbsoluteRigPosePositionPriorCostFunctor>(
                pose_prior, *normalized_from_metric_),
            prior_position_loss_function_.get(),
            cam_from_rig.params.data(),
            rig_from_world.params.data());
      }
      // Parameterize the poses of images without reprojection residuals.
      parameterized_image_ids_.insert(pose_prior.corr_data_id.id);
      prior_residual_blocks_.push_back(prior_block);
    }
  }

  void AddCameraPriorsToProblem(
      const FlatHashMap<camera_t, Camera>& camera_priors,
      const FlatHashMap<camera_t, CameraParamBounds>& camera_bounds) {
    if (!options_.camera_prior.HasAnyPrior()) {
      return;
    }

    const bool constant_camera = !options_.refine_focal_length &&
                                 !options_.refine_principal_point &&
                                 !options_.refine_extra_params;
    if (constant_camera) {
      return;
    }

    prior_camera_loss_function_ =
        CreateCeresLossFunction(options_.ceres->prior_camera_loss_function_type,
                                options_.ceres->prior_camera_loss_scale);

    for (const camera_t camera_id : parameterized_camera_ids_) {
      Camera& camera = reconstruction_.Camera(camera_id);
      if (config_.HasConstantCamIntrinsics(camera_id)) {
        continue;
      }

      const CameraParamBounds* bounds_ptr = nullptr;
      if (const auto it = camera_bounds.find(camera_id);
          it != camera_bounds.end()) {
        bounds_ptr = &it->second;
      }

      // Skip cameras whose remaining free parameters are all constant or
      // collapsed to singleton bounds.
      std::vector<bool> is_const = ConstantCameraParamMask(options_, camera);
      if (bounds_ptr != nullptr) {
        for (size_t idx = 0; idx < camera.params.size(); ++idx) {
          if (bounds_ptr->lower[idx] == bounds_ptr->upper[idx]) {
            is_const[idx] = true;
          }
        }
      }
      if (std::all_of(
              is_const.begin(), is_const.end(), [](bool c) { return c; })) {
        continue;
      }

      const Camera* prior_camera = nullptr;
      if (const auto it = camera_priors.find(camera_id);
          it != camera_priors.end() && it->second.HasPriorFocalLength()) {
        prior_camera = &it->second;
        THROW_CHECK_EQ(prior_camera->model_id, camera.model_id);
        THROW_CHECK_EQ(prior_camera->width, camera.width);
        THROW_CHECK_EQ(prior_camera->height, camera.height);
        THROW_CHECK_EQ(prior_camera->params.size(), camera.params.size());
      }

      const auto record_prior_block = [&](ceres::ResidualBlockId block_id) {
        if (block_id != nullptr) {
          prior_residual_blocks_.push_back(block_id);
        }
      };

      if (options_.refine_focal_length &&
          options_.camera_prior.focal_length_stddev > 0 &&
          prior_camera != nullptr) {
        record_prior_block(AddCameraGroupPrior(
            camera.FocalLengthIdxs(),
            bounds_ptr,
            [&](const size_t idx) {
              const double f_prior = prior_camera->params[idx];
              THROW_CHECK(std::isfinite(f_prior) && f_prior > 0.0);
              return f_prior;
            },
            [&](const size_t idx) {
              return 1.0 / (options_.camera_prior.focal_length_stddev *
                            prior_camera->params[idx]);
            },
            prior_camera_loss_function_.get(),
            camera,
            *problem_));
      }

      const bool need_pp_prior =
          options_.refine_principal_point &&
          options_.camera_prior.principal_point_stddev > 0 &&
          !camera.PrincipalPointIdxs().empty();
      const bool need_extra_prior =
          options_.refine_extra_params &&
          options_.camera_prior.extra_params_stddev > 0 &&
          !camera.ExtraParamsIdxs().empty();
      if (!need_pp_prior && !need_extra_prior) {
        continue;
      }

      const std::vector<double> default_params = CameraModelInitializeParams(
          camera.model_id, /*focal_length=*/1.0, camera.width, camera.height);

      if (need_pp_prior) {
        const double max_size = std::max(camera.width, camera.height);
        THROW_CHECK_GT(max_size, 0.0);
        const double inv_stddev =
            1.0 / (options_.camera_prior.principal_point_stddev * max_size);
        record_prior_block(AddCameraGroupPrior(
            camera.PrincipalPointIdxs(),
            bounds_ptr,
            [&](const size_t idx) { return default_params[idx]; },
            [&](const size_t) { return inv_stddev; },
            prior_camera_loss_function_.get(),
            camera,
            *problem_));
      }

      if (need_extra_prior) {
        double extra_scale = 1.0;
        if (camera.model_id == SkewedPinholeCameraModel::model_id) {
          // Skew is in pixels; convert dimensionless shear stddev to pixels.
          if (prior_camera != nullptr) {
            extra_scale = prior_camera->MeanFocalLength();
          } else if (bounds_ptr != nullptr && options_.refine_focal_length) {
            double focal_sum = 0.0;
            const span<const size_t> focal_idxs = camera.FocalLengthIdxs();
            for (const size_t idx : focal_idxs) {
              focal_sum += std::clamp(camera.params[idx],
                                      bounds_ptr->lower[idx],
                                      bounds_ptr->upper[idx]);
            }
            extra_scale = focal_sum / static_cast<double>(focal_idxs.size());
          } else {
            extra_scale = camera.MeanFocalLength();
          }
          THROW_CHECK(std::isfinite(extra_scale) && extra_scale > 0.0);
        }
        const double inv_stddev =
            1.0 / (options_.camera_prior.extra_params_stddev * extra_scale);
        record_prior_block(AddCameraGroupPrior(
            camera.ExtraParamsIdxs(),
            bounds_ptr,
            [&](const size_t idx) { return default_params[idx]; },
            [&](const size_t) { return inv_stddev; },
            prior_camera_loss_function_.get(),
            camera,
            *problem_));
      }
    }
  }

  Reconstruction& reconstruction_;
  std::optional<Sim3d> normalized_from_metric_;
  std::shared_ptr<ceres::Problem> problem_;
  std::unique_ptr<ceres::LossFunction> loss_function_;
  std::unique_ptr<ceres::LossFunction> prior_position_loss_function_;
  std::unique_ptr<ceres::LossFunction> prior_camera_loss_function_;

  std::set<camera_t> parameterized_camera_ids_;
  std::set<image_t> parameterized_image_ids_;
  FlatHashMap<point3D_t, size_t> point3D_num_observations_;
  FlatHashSet<image_t> validated_external_image_ids_;
  std::vector<ceres::ResidualBlockId> prior_residual_blocks_;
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

}  // namespace colmap
