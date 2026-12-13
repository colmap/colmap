// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/global_positioning.h"
#include "colmap/estimators/rotation_averaging.h"
#include "colmap/scene/database_cache.h"
#include "colmap/scene/pose_graph.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/sfm/incremental_triangulator.h"

#include <filesystem>
#include <functional>
#include <limits>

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
      options.ceres->loss_function_type = CeresLossFunctionType::SOFT_L1;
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
  // Reprojection error thresholds are multiplied by each image's median
  // keypoint scale (pixels at unit scale), adapting across extraction
  // resolutions and feature scales.
  IncrementalTriangulator::Options retriangulation = [] {
    IncrementalTriangulator::Options opts;
    opts.complete_max_reproj_error = 2.0;
    opts.merge_max_reproj_error = 2.0;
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

  // Control the iterative retriangulation and refinement loop (outer rounds of
  // fresh triangulation interleaved with inner loops of bundle adjustment,
  // track completion/merging, and adaptive keypoint-scale outlier filtering).
  int retriangulation_num_iterations = 3;
  int retriangulation_num_inner_iterations = 5;
  double retriangulation_max_refinement_change = 1e-3;
  double retriangulation_filter_max_reproj_error = 2.0;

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
  // each retriangulation/refinement round; it returns true if a stop has been
  // requested, in which case the pipeline terminates early and keeps the
  // current result.
  bool Solve(const GlobalMapperOptions& options,
             const std::function<bool()>& on_progress = {});

  // Run rotation averaging to estimate global rotations.
  bool RotationAveraging(const RotationEstimatorOptions& options);

  // Establish tracks from feature matches.
  void EstablishTracks(const GlobalMapperOptions& options);

  // Estimate global camera positions.
  bool GlobalPositioning(const GlobalPositionerOptions& options,
                         double max_angular_reproj_error_deg,
                         double max_normalized_reproj_error,
                         double min_tri_angle_deg);

  // Run iterative bundle adjustment to refine poses and structure. The optional
  // `on_progress` callback is invoked after each iteration and returns true if
  // a stop has been requested, in which case the iteration terminates early.
  bool IterativeBundleAdjustment(const BundleAdjustmentOptions& options,
                                 double max_normalized_reproj_error,
                                 double min_tri_angle_deg,
                                 int num_iterations,
                                 bool skip_fixed_rotation_stage = false,
                                 bool skip_joint_optimization_stage = false,
                                 const std::function<bool()>& on_progress = {});

  // Iteratively retriangulate tracks and refine poses, intrinsics, and
  // structure over multiple outer rounds of fresh triangulation interleaved
  // with inner rounds of bundle adjustment and track updates. The optional
  // `on_progress` callback is invoked after each outer round and returns true
  // if a stop has been requested.
  bool IterativeRetriangulateAndRefine(
      const IncrementalTriangulator::Options& options,
      const BundleAdjustmentOptions& ba_options,
      double filter_max_reproj_error,
      double min_tri_angle_deg,
      int num_iterations,
      int num_inner_iterations,
      double max_refinement_change,
      const std::function<bool()>& on_progress = {});

  // Getter functions.
  std::shared_ptr<class Reconstruction> Reconstruction() const;

 private:
  std::shared_ptr<const DatabaseCache> database_cache_;
  std::shared_ptr<class PoseGraph> pose_graph_;
  std::shared_ptr<class Reconstruction> reconstruction_;
};

}  // namespace colmap
