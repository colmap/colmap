// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment_arael.h"
#include "colmap/math/math.h"
#include "colmap/scene/camera.h"
#include "colmap/scene/reconstruction_manager.h"
#include "colmap/sfm/incremental_mapper.h"
#include "colmap/util/base_controller.h"
#include "colmap/util/hash_containers.h"

#include <cmath>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace colmap {

class Timer;

struct IncrementalPipelineBackendOptions {
  // The arael options of local and global bundle adjustment, with arael's GPU:
  // ba_use_gpu and ba_gpu_index do not apply to it. Local bundle adjustment
  // stays on the host if the GPU cannot assemble the model
  // (AraelGpuCanAssemble). The iteration limits and the thread count of
  // IncrementalPipelineOptions override theirs.
  std::shared_ptr<AraelBundleAdjustmentOptions> ba_arael;

  IncrementalPipelineBackendOptions();
  IncrementalPipelineBackendOptions(
      const IncrementalPipelineBackendOptions& other);
  IncrementalPipelineBackendOptions& operator=(
      const IncrementalPipelineBackendOptions& other);
  IncrementalPipelineBackendOptions(IncrementalPipelineBackendOptions&& other) =
      default;
  IncrementalPipelineBackendOptions& operator=(
      IncrementalPipelineBackendOptions&& other) = default;
};

// NOLINTNEXTLINE(clang-analyzer-optin.performance.Padding)
struct IncrementalPipelineOptions : public IncrementalPipelineBackendOptions {
  // The minimum number of matches for inlier matches to be considered.
  int min_num_matches = 15;

  // Whether to ignore the inlier matches of watermark image pairs.
  bool ignore_watermarks = false;

  // Whether to reconstruct multiple sub-models.
  bool multiple_models = true;

  // The number of sub-models to reconstruct.
  int max_num_models = 50;

  // The maximum number of overlapping images between sub-models. If the
  // current sub-models shares more than this number of images with another
  // model, then the reconstruction is stopped.
  int max_model_overlap = 20;

  // The minimum number of registered images of a sub-model, otherwise the
  // sub-model is discarded. Note that the first sub-model is always kept
  // independent of size. If the model contains at least half of the total
  // number of images, we also always keep it.
  int min_model_size = 10;

  // The image identifiers used to initialize the reconstruction. Note that
  // only one or both image identifiers can be specified. In the former case,
  // the second image is automatically determined.
  int init_image_id1 = -1;
  int init_image_id2 = -1;

  // The number of trials to initialize the reconstruction.
  int init_num_trials = 200;

  // Enable fallback to structure-less image registration using 2D-2D
  // correspondences, if structured-based registration fails using 2D-3D
  // correspondences.
  bool structure_less_registration_fallback = true;

  // Only use structure-less and skip structure-based image registration.
  bool structure_less_registration_only = false;

  // Whether to extract colors for reconstructed points.
  bool extract_colors = true;

  // The number of threads to use during reconstruction.
  int num_threads = -1;

  // PRNG seed for all stochastic methods during reconstruction.
  int random_seed = -1;

  // Thresholds for filtering images with degenerate intrinsics.
  double min_focal_length_ratio = kDefaultMinFocalLengthRatio;
  double max_focal_length_ratio = kDefaultMaxFocalLengthRatio;
  double max_extra_param = kDefaultMaxExtraParam;

  // Which camera parameters to optimize during the reconstruction.
  bool ba_refine_focal_length = true;
  bool ba_refine_principal_point = false;
  bool ba_refine_extra_params = true;

  // Weight for a soft Gaussian prior pulling refined camera extra parameters
  // toward each model's neutral default (not a user-provided calibration)
  // during bundle adjustment. A weight of 0 disables the prior. See
  // BundleAdjustmentOptions::camera_prior.extra_params_weight for details.
  double ba_extra_params_prior_weight = 5.0;

  // Whether to constrain the camera intrinsics during bundle adjustment to
  // the same bounds that the degenerate intrinsics filter above applies. Note
  // that because bounded parameters stay within these thresholds, the post-BA
  // bogus-intrinsics reset filter will not trigger for refined groups. AUTO
  // enables bounds for models whose projection can fail outside a parameter
  // domain (currently EUCM). See BundleAdjustmentOptions::camera_bounds.
  CameraParamBoundsMode ba_bound_camera_params = CameraParamBoundsMode::AUTO;

  // Whether to optimize rig poses during the reconstruction.
  bool ba_refine_sensor_from_rig = true;

  // The minimum number of residuals per bundle adjustment problem to
  // enable multi-threading solving of the problems.
  int ba_min_num_residuals_for_cpu_multi_threading = 50000;

  // Ceres solver function tolerance for local bundle adjustment
  double ba_local_function_tolerance = 0.0;

  // The maximum number of local bundle adjustment iterations. If -1, the
  // default of the configured bundle adjustment backend is used.
  int ba_local_max_num_iterations = -1;

  // The growth rates after which to perform global bundle adjustment.
  double ba_global_frames_ratio = 1.1;
  double ba_global_points_ratio = 1.1;
  int ba_global_frames_freq = 500;
  int ba_global_points_freq = 250000;

  // Ceres solver function tolerance for global bundle adjustment
  double ba_global_function_tolerance = 0.0;

  // The maximum number of global bundle adjustment iterations. If -1, the
  // default of the configured bundle adjustment backend is used.
  int ba_global_max_num_iterations = -1;

  // The thresholds for iterative bundle adjustment refinements.
  int ba_local_max_refinements = 2;
  double ba_local_max_refinement_change = 0.001;
  int ba_global_max_refinements = 5;
  double ba_global_max_refinement_change = 0.0005;

  // Whether to use Ceres' CUDA sparse linear algebra library, if available.
  bool ba_use_gpu = false;
  // GPU device index for bundle adjustment (-1 = auto-select).
  std::string ba_gpu_index = "-1";

  // Image-count thresholds for automatic Ceres solver selection in both local
  // and global bundle adjustment. These do not affect the Caspar backend.
  // The defaults mirror CeresBundleAdjustmentOptions; the
  // DefaultSolverThresholds test guards against drift.
  int ba_min_num_images_gpu_solver = 50;
  int ba_max_num_images_direct_dense_cpu_solver = 50;
  int ba_max_num_images_direct_sparse_cpu_solver = 1000;
  int ba_max_num_images_direct_dense_gpu_solver = 200;
  int ba_max_num_images_direct_sparse_gpu_solver = 4000;

  // Bundle adjustment solver backend for local bundle adjustment.
  BundleAdjustmentBackend ba_local_backend = BundleAdjustmentBackend::CERES;

  // Bundle adjustment solver backend for global bundle adjustment.
  BundleAdjustmentBackend ba_global_backend = BundleAdjustmentBackend::CERES;

  // Whether to use priors on the camera positions.
  bool use_prior_position = false;

  // Per-axis fallback position standard deviation [m] (East, North, Up for ENU
  // / GPS priors) used when a PosePrior lacks a finite covariance matrix, or
  // unconditionally when overwrite_prior_position_covariance is true.
  Eigen::Vector3d prior_position_stddev = Eigen::Vector3d::Ones();

  // Whether to ignore per-prior covariances and overwrite them in memory with
  // diag(prior_position_stddev^2). Does not mutate the database.
  bool overwrite_prior_position_covariance = false;

  // Whether to use a robust loss on prior camera positions.
  bool use_robust_loss_on_prior_position = false;

  // Threshold on the residual for the robust position prior loss
  // (sqrt of chi2 for 3DOF at 95% = 2.795).
  double prior_position_loss_scale = std::sqrt(kChiSquare95ThreeDof);

  // Path to a folder with reconstruction snapshots during incremental
  // reconstruction. Snapshots will be saved according to the specified
  // frequency of registered images.
  std::filesystem::path snapshot_path;
  int snapshot_frames_freq = 0;

  // The image path at which to find the images to extract point colors.
  // If not specified, all point colors will be black.
  std::filesystem::path image_path;

  // Optional list of image names to reconstruct. If no images are specified,
  // all images will be reconstructed by default.
  std::vector<std::string> image_names;

  // Whether to load all images from the database, including those without
  // correspondences. Only useful for triangulation where all images are
  // already registered and should retain their keypoints. Should not be
  // enabled for incremental SfM.
  bool load_all_images = false;

  // If reconstruction is provided as input, fix the existing frame poses.
  bool fix_existing_frames = false;

  // List of rigs for which to fix the sensor_from_rig transformation,
  // independent of ba_refine_sensor_from_rig.
  FlatHashSet<rig_t> constant_rigs;

  // List of cameras for which to fix the camera parameters independent
  // of refine_focal_length, refine_principal_point, and refine_extra_params.
  FlatHashSet<camera_t> constant_cameras;

  // Maximum runtime in seconds for the reconstruction process.
  // If set to a non-positive value, the process will run until completion.
  int max_runtime_seconds = -1;

  IncrementalMapper::Options mapper;
  IncrementalTriangulator::Options triangulation;

  IncrementalMapper::Options Mapper() const;
  IncrementalTriangulator::Options Triangulation() const;
  BundleAdjustmentOptions LocalBundleAdjustment() const;
  BundleAdjustmentOptions GlobalBundleAdjustment() const;

  // Returns the effective maximum number of local/global bundle adjustment
  // iterations. If the respective option is set to -1, the default of the
  // configured bundle adjustment backend is returned.
  int EffBaLocalMaxNumIterations() const;
  int EffBaGlobalMaxNumIterations() const;

  inline bool IsInitialPairProvided() const {
    return init_image_id1 != -1 && init_image_id2 != -1;
  }

  bool Check() const;
};

// Class that controls the incremental mapping procedure by iteratively
// initializing reconstructions from the same scene graph.
class IncrementalPipeline : public BaseController {
 public:
  enum CallbackType {
    INITIAL_IMAGE_PAIR_REG_CALLBACK,
    NEXT_IMAGE_REG_CALLBACK,
    LAST_IMAGE_REG_CALLBACK,
  };

  enum class Status {
    SUCCESS,
    INTERRUPTED,
    CONTINUE,
    STOP,
    NO_INITIAL_PAIR,
    BAD_INITIAL_PAIR,
    UNKNOWN_SENSOR_FROM_RIG,
  };

  IncrementalPipeline(
      std::shared_ptr<IncrementalPipelineOptions> options,
      std::shared_ptr<class Database> database,
      std::shared_ptr<class ReconstructionManager> reconstruction_manager);

  IncrementalPipeline(
      std::shared_ptr<IncrementalPipelineOptions> options,
      std::shared_ptr<class DatabaseCache> database_cache,
      std::shared_ptr<class ReconstructionManager> reconstruction_manager);

  void Run() override;

  // Getter functions for python pipelines.
  std::shared_ptr<const IncrementalPipelineOptions> Options() const {
    return options_;
  }
  const std::shared_ptr<class ReconstructionManager>& ReconstructionManager()
      const {
    return reconstruction_manager_;
  }
  const std::shared_ptr<class DatabaseCache>& DatabaseCache() const {
    return database_cache_;
  }

  Status Reconstruct(IncrementalMapper& mapper,
                     const IncrementalMapper::Options& mapper_options,
                     bool continue_reconstruction);

  Status ReconstructSubModel(
      IncrementalMapper& mapper,
      const IncrementalMapper::Options& mapper_options,
      const std::shared_ptr<Reconstruction>& reconstruction);

  Status InitializeReconstruction(
      IncrementalMapper& mapper,
      const IncrementalMapper::Options& mapper_options,
      Reconstruction& reconstruction);

  void TriangulateReconstruction(
      const std::shared_ptr<Reconstruction>& reconstruction);

  bool CheckRunGlobalRefinement(const Reconstruction& reconstruction,
                                size_t ba_prev_num_reg_images,
                                size_t ba_prev_num_points);

  bool CheckReachedMaxRuntime() const;

 private:
  void RegisterCallbacks();

  const std::shared_ptr<IncrementalPipelineOptions> options_;
  std::shared_ptr<class ReconstructionManager> reconstruction_manager_;
  std::shared_ptr<class DatabaseCache> database_cache_;
  std::shared_ptr<Timer> total_run_timer_;
};

}  // namespace colmap
