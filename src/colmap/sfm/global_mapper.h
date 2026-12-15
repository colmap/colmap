// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/global_positioning.h"
#include "colmap/estimators/global_positioning_imu.h"
#include "colmap/estimators/rotation_averaging.h"
#include "colmap/inertial/imu_edges.h"
#include "colmap/inertial/preintegration.h"
#include "colmap/scene/database_cache.h"
#include "colmap/scene/imu.h"
#include "colmap/scene/pose_graph.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/sfm/incremental_triangulator.h"

#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <unordered_map>
#include <vector>

namespace colmap {

struct GlobalMapperOptions {
  // Number of threads.
  int num_threads = -1;

  // PRNG seed for all stochastic methods during reconstruction.
  // If -1 (default), the seed is derived from the current time
  // (non-deterministic). If >= 0, the pipeline is deterministic with the given
  // seed.
  int random_seed = -1;

  // The image path at which to find the images to extract point colors.
  // If not specified, all point colors will be black.
  std::filesystem::path image_path;

  // When false, treat each non-ref sensor's cam_from_rig as a pre-calibrated.
  bool refine_sensor_from_rig = true;

  // Options for each component.
  RotationEstimatorOptions rotation_averaging;
  GlobalPositionerOptions global_positioning;
  BundleAdjustmentOptions bundle_adjustment = [] {
    BundleAdjustmentOptions options;
    options.min_track_length = 3;
    options.print_summary = false;
    if (options.ceres) {
      options.ceres->loss_function_type = CeresLossFunctionType::HUBER;
      options.ceres->use_gpu = true;
      // TODO: Investigate whether disabling auto solver selection and using
      // explicit SPARSE_SCHUR is necessary for global SfM, or if we can just
      // rely on COLMAP's auto selection.
      options.ceres->auto_select_solver_type = false;
      options.ceres->solver_options.function_tolerance = 1e-5;
      options.ceres->solver_options.gradient_tolerance = 1e-10;
      options.ceres->solver_options.parameter_tolerance = 1e-8;
      options.ceres->solver_options.max_num_iterations = 200;
      options.ceres->solver_options.linear_solver_type = ceres::SPARSE_SCHUR;
    }
    return options;
  }();
  IncrementalTriangulator::Options retriangulation = [] {
    IncrementalTriangulator::Options opts;
    opts.complete_max_reproj_error = 15.0;
    opts.merge_max_reproj_error = 15.0;
    opts.min_angle = 1.0;
    return opts;
  }();

  // Track establishment options.
  // Max pixel distance between observations of the same track within one image.
  double track_intra_image_consistency_threshold = 10.;
  // Required number of tracks per view before early stopping.
  int track_required_tracks_per_view = std::numeric_limits<int>::max();
  // Minimum number of views per track.
  int track_min_num_views_per_track = 3;
  // Maximum number of views per track. Longer tracks are discarded.
  int track_max_num_views_per_track = 100;
  // Maximum total number of tracks to establish. Tracks are selected in order
  // of decreasing length, so the longest tracks are kept. Use this to bound
  // memory usage on large datasets. By default, there is no limit.
  int keep_max_num_tracks = std::numeric_limits<int>::max();

  // Thresholds for each component.
  double max_angular_reproj_error_deg = 1.;   // for global positioning
  double max_normalized_reproj_error = 1e-2;  // for bundle adjustment
  double min_tri_angle_deg = 1.;              // for triangulation

  // GPU device index for bundle adjustment, shared by the Ceres and Caspar
  // backends (-1 = auto-select).
  std::string ba_gpu_index = "-1";

  // Control the number of iterations for bundle adjustment.
  int ba_num_iterations = 3;

  // Whether to skip the fixed-rotation stage in bundle adjustment.
  // By default, BA runs in two stages: first with fixed rotations (position
  // only), then with full optimization. Setting this to true skips the first
  // stage and runs full optimization directly.
  bool ba_skip_fixed_rotation_stage = false;

  // Whether to skip the joint optimization stage in bundle adjustment.
  // When set to true, only the fixed-rotation stage is run (optimizing
  // positions only). This is mutually exclusive with
  // ba_skip_fixed_rotation_stage.
  bool ba_skip_joint_optimization_stage = false;

  // Use the IMU data of the database cache: preintegrated IMU edges between
  // the frames of each rig with IMU data constrain rotation averaging and
  // global positioning, which then estimates metric scale and gravity.
  bool use_imu = true;

  // With use_imu, add the IMU residuals to bundle adjustment (see
  // BundleAdjustmentImuOptions in bundle_adjustment), starting from the IMU
  // states of global positioning. Otherwise, bundle adjustment and
  // retriangulation do not use the IMU, so the reconstruction keeps the metric
  // scale only if both are skipped.
  bool use_imu_in_bundle_adjustment = true;

  // With the IMU in bundle adjustment, the refinement of the retriangulation
  // runs up to this many bundle adjustments of the poses, structure and IMU,
  // each followed by track completion, merging and filtering, until fewer
  // than 0.05% of the observations change. The merged tracks (e.g. loop
  // closures) then also correct the poses. If 0, the refinement adjusts only
  // the points, as without the IMU.
  int imu_retriangulation_num_refinements = 3;

  // Preintegration of the IMU between frames.
  ImuPreintegrationOptions imu_preintegration = [] {
    ImuPreintegrationOptions options;
    options.method = ImuIntegrationMethod::MIDPOINT;
    return options;
  }();

  // Minimum time [s] between the frames with an IMU state (see
  // SelectImuStateFrames). 0 uses all frames with a timestamp.
  double imu_state_time_step = 0;

  // Weight of the inertial rotation residuals in rotation averaging, relative
  // to relative rotations with a standard deviation of 1 degree. Disabled if
  // <= 0. Otherwise, rotation averaging uses the CERES backend.
  double imu_rotation_averaging_weight = 1.0;

  // Global positioning with IMU.
  GlobalPositioningImuOptions imu_global_positioning;

  // Control the flow of the global sfm
  bool skip_rotation_averaging = false;
  bool skip_track_establishment = false;
  bool skip_global_positioning = false;
  bool skip_bundle_adjustment = false;
  bool skip_retriangulation = false;

  RotationEstimatorOptions RotationAveraging() const;
  GlobalPositionerOptions GlobalPositioning() const;
  BundleAdjustmentOptions BundleAdjustment() const;
  IncrementalTriangulator::Options Retriangulation() const;
};

class GlobalMapper {
 public:
  explicit GlobalMapper(std::shared_ptr<const DatabaseCache> database_cache);

  // Prepare the mapper for a new reconstruction. This will initialize the
  // reconstruction from the database and the pose graph from the database or,
  // if pose_graph is given, from its subgraph between the images of the
  // database cache. The latter lets callers provide precomputed edge data, such
  // as rotation covariances.
  void BeginReconstruction(
      const std::shared_ptr<Reconstruction>& reconstruction,
      const PoseGraph* pose_graph = nullptr);

  // Run the global SfM pipeline. The optional `on_progress` callback is invoked
  // after global positioning, after each bundle-adjustment iteration, and after
  // retriangulation/refinement; it returns true if a stop has been requested,
  // in which case the pipeline terminates early and keeps the current result.
  bool Solve(const GlobalMapperOptions& options,
             const std::function<bool()>& on_progress = {});

  // Preintegrate the IMU data of the database cache between consecutive
  // frames with a timestamp, see SelectImuStateFrames and
  // PreintegrateImuEdges. Resets the IMU states.
  void PreintegrateImu(const ImuPreintegrationOptions& options,
                       double state_time_step = 0);

  // Run rotation averaging to estimate global rotations. If imu_weight > 0,
  // the IMU edges add inertial rotation residuals with this weight and the
  // CERES backend is used.
  bool RotationAveraging(const RotationEstimatorOptions& options,
                         double imu_weight = 0);

  // Establish tracks from feature matches.
  void EstablishTracks(const GlobalMapperOptions& options);

  // Estimate global camera positions. With IMU options and IMU edges, global
  // positioning uses the IMU (RunGlobalPositioningWithImu), which yields a
  // metric reconstruction and the IMU states. Fails if global positioning
  // with IMU fails, instead of continuing without the IMU.
  bool GlobalPositioning(const GlobalPositionerOptions& options,
                         double max_angular_reproj_error_deg,
                         double max_normalized_reproj_error,
                         double min_tri_angle_deg,
                         const std::optional<GlobalPositioningImuOptions>&
                             imu_options = std::nullopt);

  // Run iterative bundle adjustment to refine poses and structure. The optional
  // `on_progress` callback is invoked after each iteration and returns true if
  // a stop has been requested, in which case the iteration terminates early.
  // With use_imu and the IMU states of global positioning with IMU, the bundle
  // adjustments add the IMU residuals and refine the IMU states and gravity.
  bool IterativeBundleAdjustment(const BundleAdjustmentOptions& options,
                                 double max_normalized_reproj_error,
                                 double min_tri_angle_deg,
                                 int num_iterations,
                                 bool skip_fixed_rotation_stage = false,
                                 bool skip_joint_optimization_stage = false,
                                 const std::function<bool()>& on_progress = {},
                                 bool use_imu = false);

  // Iteratively retriangulate tracks and refine to improve structure. With
  // use_imu, as in IterativeBundleAdjustment, the bundle adjustments add the
  // IMU residuals, and the refinement runs imu_num_refinements bundle
  // adjustments with the IMU (see
  // GlobalMapperOptions::imu_retriangulation_num_refinements).
  bool IterativeRetriangulateAndRefine(
      const IncrementalTriangulator::Options& options,
      const BundleAdjustmentOptions& ba_options,
      double max_normalized_reproj_error,
      double min_tri_angle_deg,
      bool use_imu = false,
      int imu_num_refinements = 0);

  // Getter functions.
  std::shared_ptr<class Reconstruction> Reconstruction() const;
  // The preintegrated IMU edges per rig.
  const std::vector<RigImuEdges>& ImuEdges() const;
  // Velocities (in the units of the reconstruction) and biases of the frames
  // with an IMU state, estimated by global positioning with IMU and refined by
  // bundle adjustment with IMU. Cleared by Solve if bundle adjustment or
  // retriangulation run afterwards without the IMU.
  const std::unordered_map<frame_t, ImuState>& ImuStates() const;
  // Unit gravity direction in the world frame, estimated by global positioning
  // with IMU and refined by bundle adjustment with IMU.
  const Eigen::Vector3d& ImuGravityDirection() const;
  // Summary of the last global positioning with IMU.
  const GlobalPositioningImuSummary& ImuGlobalPositioningSummary() const;

 private:
  // The IMU priors of bundle adjustment: the IMU edges, states, and gravity
  // direction, if use_imu and there are IMU states.
  BundleAdjustmentPriors ImuBundleAdjustmentPriors(bool use_imu);

  std::shared_ptr<const DatabaseCache> database_cache_;
  std::shared_ptr<class PoseGraph> pose_graph_;
  std::shared_ptr<class Reconstruction> reconstruction_;
  std::vector<RigImuEdges> imu_edges_;
  std::unordered_map<frame_t, ImuState> imu_states_;
  Eigen::Vector3d imu_gravity_direction_ = Eigen::Vector3d::Zero();
  GlobalPositioningImuSummary imu_global_positioning_summary_;
};

}  // namespace colmap
