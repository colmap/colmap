// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/global_mapper.h"

#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/rotation_averaging.h"
#include "colmap/estimators/rotation_averaging_ceres.h"
#include "colmap/estimators/rotation_averaging_imu.h"
#include "colmap/math/math.h"
#include "colmap/math/union_find.h"
#include "colmap/scene/projection.h"
#include "colmap/sfm/incremental_mapper.h"
#include "colmap/sfm/observation_manager.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/logging.h"
#include "colmap/util/misc.h"
#include "colmap/util/timer.h"

#include <algorithm>

namespace colmap {
namespace {

// The frame whose images observe the most 3D points.
frame_t MostObservedFrame(const Reconstruction& reconstruction,
                          const BundleAdjustmentConfig& config) {
  std::unordered_map<frame_t, size_t> num_observations;
  for (const image_t image_id : config.Images()) {
    const Image& image = reconstruction.Image(image_id);
    num_observations[image.FrameId()] += image.NumPoints3D();
  }
  frame_t best_frame_id = kInvalidFrameId;
  size_t best_num_observations = 0;
  for (const auto& [frame_id, num] : num_observations) {
    if (best_frame_id == kInvalidFrameId || num > best_num_observations ||
        (num == best_num_observations && frame_id < best_frame_id)) {
      best_frame_id = frame_id;
      best_num_observations = num;
    }
  }
  return best_frame_id;
}

bool RunBundleAdjustment(const BundleAdjustmentOptions& options,
                         Reconstruction& reconstruction,
                         const BundleAdjustmentPriors& priors = {}) {
  if (reconstruction.NumImages() == 0) {
    LOG(ERROR) << "Cannot run bundle adjustment: no registered images";
    return false;
  }
  if (reconstruction.NumPoints3D() == 0) {
    LOG(ERROR) << "Cannot run bundle adjustment: no 3D points to optimize";
    return false;
  }

  BundleAdjustmentConfig ba_config;
  for (const auto& [image_id, image] : reconstruction.Images()) {
    if (image.HasPose()) {
      ba_config.AddImage(image_id);
    }
  }

  // With the IMU, the scale and the direction of gravity are observed and only
  // the rotation and translation of the world remain free. Hold them with the
  // pose of the best-observed frame: left to the damping alone, as in the
  // vision-only problem, the IMU problem converged to less accurate maps.
  if (priors.imu.IsSet()) {
    const frame_t gauge_frame_id = MostObservedFrame(reconstruction, ba_config);
    if (gauge_frame_id != kInvalidFrameId) {
      ba_config.SetConstantRigFromWorldPose(gauge_frame_id);
    }
  }

  BundleAdjustmentOptions ba_options = options;
  if (priors.imu.IsSet() &&
      ba_options.backend != BundleAdjustmentBackend::CERES) {
    VLOG(2) << "Using the CERES backend for the IMU residuals";
    ba_options.backend = BundleAdjustmentBackend::CERES;
  }
  auto ba = CreateDefaultBundleAdjuster(
      ba_options, ba_config, reconstruction, priors);

  return ba->Solve()->IsSolutionUsable();
}

BundleAdjustmentOptions RefinementBundleAdjustmentOptions(
    const BundleAdjustmentOptions& ba_options) {
  BundleAdjustmentOptions custom_ba_options = ba_options;
  custom_ba_options.refine_focal_length = false;
  custom_ba_options.refine_principal_point = false;
  custom_ba_options.refine_extra_params = false;
  custom_ba_options.refine_sensor_from_rig = false;
  custom_ba_options.refine_rig_from_world = false;
  custom_ba_options.print_summary = false;
  custom_ba_options.min_track_length = 0;
  if (custom_ba_options.ceres) {
    custom_ba_options.ceres->loss_function_type =
        CeresLossFunctionType::TRIVIAL;
    custom_ba_options.ceres->solver_options.function_tolerance = 0.0;
    custom_ba_options.ceres->solver_options.gradient_tolerance = 1.0;
    custom_ba_options.ceres->solver_options.parameter_tolerance = 0.0;
    custom_ba_options.ceres->solver_options.max_num_iterations = 50;
    custom_ba_options.ceres->solver_options.max_linear_solver_iterations = 100;
  }
  return custom_ba_options;
}

}  // namespace

RotationEstimatorOptions GlobalMapperOptions::RotationAveraging() const {
  RotationEstimatorOptions opts = rotation_averaging;
  opts.refine_sensor_from_rig = refine_sensor_from_rig;
  opts.ceres->solver_options.num_threads = num_threads;
  if (random_seed >= 0) {
    opts.random_seed = random_seed;
  }
  return opts;
}

GlobalPositionerOptions GlobalMapperOptions::GlobalPositioning() const {
  GlobalPositionerOptions opts = global_positioning;
  opts.refine_sensor_from_rig = refine_sensor_from_rig;
  opts.solver_options.num_threads = num_threads;
  if (random_seed >= 0) {
    opts.random_seed = random_seed;
    opts.use_parameter_block_ordering = false;
  }
  return opts;
}

BundleAdjustmentOptions GlobalMapperOptions::BundleAdjustment() const {
  BundleAdjustmentOptions opts = bundle_adjustment;
  opts.refine_sensor_from_rig = refine_sensor_from_rig;
  if (opts.ceres) {
    opts.ceres->solver_options.num_threads = num_threads;
    opts.ceres->gpu_index = ba_gpu_index;
  }
  if (opts.caspar) {
    opts.caspar->gpu_index = ba_gpu_index;
  }
  return opts;
}

IncrementalTriangulator::Options GlobalMapperOptions::Retriangulation() const {
  IncrementalTriangulator::Options opts = retriangulation;
  if (random_seed >= 0) {
    opts.random_seed = random_seed;
  }
  return opts;
}

GlobalMapper::GlobalMapper(std::shared_ptr<const DatabaseCache> database_cache)
    : database_cache_(std::move(THROW_CHECK_NOTNULL(database_cache))) {}

void GlobalMapper::BeginReconstruction(
    const std::shared_ptr<class Reconstruction>& reconstruction,
    const PoseGraph* pose_graph) {
  THROW_CHECK_NOTNULL(reconstruction);
  reconstruction_ = reconstruction;
  reconstruction_->Load(*database_cache_);
  if (pose_graph != nullptr) {
    FlatHashSet<image_t> image_ids;
    image_ids.reserve(database_cache_->NumImages());
    for (const auto& [image_id, _] : database_cache_->Images()) {
      image_ids.insert(image_id);
    }
    pose_graph_ = std::make_shared<PoseGraph>(pose_graph->Subgraph(image_ids));
  } else {
    pose_graph_ = std::make_shared<PoseGraph>();
    pose_graph_->Load(*database_cache_->CorrespondenceGraph());
  }
}

std::shared_ptr<Reconstruction> GlobalMapper::Reconstruction() const {
  return reconstruction_;
}

const std::vector<RigImuEdges>& GlobalMapper::ImuEdges() const {
  return imu_edges_;
}

const std::unordered_map<frame_t, ImuState>& GlobalMapper::ImuStates() const {
  return imu_states_;
}

const Eigen::Vector3d& GlobalMapper::ImuGravityDirection() const {
  return imu_gravity_direction_;
}

const GlobalPositioningImuSummary& GlobalMapper::ImuGlobalPositioningSummary()
    const {
  return imu_global_positioning_summary_;
}

BundleAdjustmentPriors GlobalMapper::ImuBundleAdjustmentPriors(
    const bool use_imu) {
  BundleAdjustmentPriors priors;
  if (use_imu && !imu_states_.empty()) {
    priors.imu.edges = &imu_edges_;
    priors.imu.states = &imu_states_;
    priors.imu.gravity_direction = &imu_gravity_direction_;
  }
  return priors;
}

void GlobalMapper::PreintegrateImu(const ImuPreintegrationOptions& options,
                                   double state_time_step) {
  imu_edges_.clear();
  imu_states_.clear();
  size_t num_edges = 0;
  for (const ImuData& imu_data : database_cache_->ImuData()) {
    std::vector<frame_t> frame_ids;
    frame_ids.reserve(imu_data.frame_timestamps.size());
    for (const auto& [frame_id, _] : imu_data.frame_timestamps) {
      frame_ids.push_back(frame_id);
    }
    RigImuEdges& rig_edges = imu_edges_.emplace_back();
    rig_edges.rig_id = imu_data.rig_id;
    rig_edges.imu_from_rig = imu_data.imu_from_rig;
    rig_edges.edges = PreintegrateImuEdges(
        imu_data,
        SelectImuStateFrames(imu_data, frame_ids, state_time_step),
        options);
    num_edges += rig_edges.edges.size();
  }
  LOG(INFO) << "Preintegrated " << num_edges << " IMU edges of "
            << imu_edges_.size() << " rigs";
}

bool GlobalMapper::RotationAveraging(const RotationEstimatorOptions& options,
                                     double imu_weight) {
  THROW_CHECK_NOTNULL(reconstruction_);
  THROW_CHECK_NOTNULL(pose_graph_);

  if (pose_graph_->Empty()) {
    LOG(ERROR) << "Cannot continue with empty pose graph";
    return false;
  }

  // Read pose priors from the database cache.
  const std::vector<PosePrior>& pose_priors = database_cache_->PosePriors();

  MaybeEstimatePoseGraphRotationCovariances(
      options, *database_cache_, *pose_graph_);

  // First pass: solve rotation averaging on all frames, then filter outlier
  // pairs by rotation error and de-register frames outside the largest
  // connected component.
  RotationEstimatorOptions custom_options = options;
  custom_options.filter_unregistered = false;

  // Gyro biases of the inertial rotation residuals, shared by the solves.
  std::unordered_map<frame_t, ImuState> imu_states;
  if (imu_weight > 0 && !imu_edges_.empty()) {
    if (options.use_gravity) {
      LOG(WARNING) << "The CERES backend of rotation averaging, and with it "
                      "the inertial rotation residuals, is not used with "
                      "gravity priors";
    }
    custom_options.backend = RotationAveragingBackend::CERES;
    custom_options.add_ceres_residuals =
        [this, imu_weight, &imu_states, hook = options.add_ceres_residuals](
            class Reconstruction& reconstruction, ceres::Problem& problem) {
          if (hook) {
            hook(reconstruction, problem);
          }
          const size_t num_residuals = AddImuRotationAveragingResiduals(
              imu_edges_, imu_weight, reconstruction, imu_states, problem);
          VLOG(1) << "Added " << num_residuals
                  << " inertial rotation residuals";
        };
  }

  if (!RunRotationAveraging(
          custom_options, *pose_graph_, *reconstruction_, pose_priors)) {
    return false;
  }

  // Second pass: re-solve on registered frames only to refine rotations
  // after outlier removal.
  custom_options.filter_unregistered = true;
  if (!RunRotationAveraging(
          custom_options, *pose_graph_, *reconstruction_, pose_priors)) {
    return false;
  }

  VLOG(1) << reconstruction_->NumRegImages() << " / "
          << reconstruction_->NumImages()
          << " images are within the connected component.";

  if (!imu_states.empty()) {
    std::vector<double> gyro_bias_norms;
    gyro_bias_norms.reserve(imu_states.size());
    for (const auto& [_, imu_state] : imu_states) {
      gyro_bias_norms.push_back(imu_state.bias_gyro().norm());
    }
    LOG(INFO) << "Rotation averaging with IMU on " << imu_states.size()
              << " frames, median gyro bias " << Median(gyro_bias_norms)
              << " rad/s";
  }

  return true;
}

void GlobalMapper::EstablishTracks(const GlobalMapperOptions& options) {
  using Observation = std::pair<image_t, point2D_t>;
  THROW_CHECK_EQ(reconstruction_->NumPoints3D(), 0);

  // Build keypoints map from registered images.
  NodeHashMap<image_t, std::vector<Eigen::Vector2d>> image_id_to_keypoints;
  for (const auto image_id : reconstruction_->RegImageIds()) {
    const auto& image = reconstruction_->Image(image_id);
    std::vector<Eigen::Vector2d> points;
    points.reserve(image.NumPoints2D());
    for (const auto& point2D : image.Points2D()) {
      points.push_back(point2D.xy);
    }
    image_id_to_keypoints.emplace(image_id, std::move(points));
  }

  auto corr_graph = database_cache_->CorrespondenceGraph();

  // Union all matching observations.
  UnionFind<Observation, PairHash> uf;
  FeatureMatches matches;
  for (const auto& [pair_id, edge] : pose_graph_->ValidEdges()) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    THROW_CHECK(image_id_to_keypoints.count(image_id1))
        << "Missing keypoints for image " << image_id1;
    THROW_CHECK(image_id_to_keypoints.count(image_id2))
        << "Missing keypoints for image " << image_id2;
    corr_graph->ExtractMatchesBetweenImages(image_id1, image_id2, matches);
    for (const auto& match : matches) {
      const Observation obs1(image_id1, match.point2D_idx1);
      const Observation obs2(image_id2, match.point2D_idx2);
      if (obs2 < obs1) {
        uf.Union(obs1, obs2);
      } else {
        uf.Union(obs2, obs1);
      }
    }
  }

  // Group observations by their root.
  uf.Compress();
  NodeHashMap<Observation, std::vector<Observation>, PairHash> track_map;
  for (const auto& [obs, root] : uf.Parents()) {
    track_map[root].push_back(obs);
  }
  LOG(INFO) << "Established " << track_map.size() << " tracks from "
            << uf.Parents().size() << " observations";

  // Validate tracks, check consistency, and collect valid ones with lengths.
  NodeHashMap<point3D_t, Point3D> candidate_points3D;
  std::vector<std::pair<size_t, point3D_t>> track_lengths;
  size_t discarded_counter = 0;
  point3D_t next_point3D_id = 0;

  for (const auto& [track_id, observations] : track_map) {
    NodeHashMap<image_t, std::vector<Eigen::Vector2d>> image_id_set;
    Point3D point3D;
    bool is_consistent = true;

    for (const auto& [image_id, feature_id] : observations) {
      const Eigen::Vector2d& xy =
          image_id_to_keypoints.at(image_id).at(feature_id);

      auto it = image_id_set.find(image_id);
      if (it != image_id_set.end()) {
        for (const auto& existing_xy : it->second) {
          const double sq_threshold =
              options.track_intra_image_consistency_threshold *
              options.track_intra_image_consistency_threshold;
          if ((existing_xy - xy).squaredNorm() > sq_threshold) {
            is_consistent = false;
            break;
          }
        }
        if (!is_consistent) {
          ++discarded_counter;
          break;
        }
        it->second.push_back(xy);
      } else {
        image_id_set[image_id].push_back(xy);
      }
      point3D.track.AddElement(image_id, feature_id);
    }

    if (!is_consistent) continue;

    const size_t num_images = image_id_set.size();
    if (num_images <
            static_cast<size_t>(options.track_min_num_views_per_track) ||
        num_images >
            static_cast<size_t>(options.track_max_num_views_per_track)) {
      continue;
    }

    const point3D_t point3D_id = next_point3D_id++;
    track_lengths.emplace_back(point3D.track.Length(), point3D_id);
    candidate_points3D.emplace(point3D_id, std::move(point3D));
  }

  LOG(INFO) << "Kept " << candidate_points3D.size() << " tracks, discarded "
            << discarded_counter << " due to inconsistency";

  // Sort tracks by length (descending) and select for problem.
  std::sort(track_lengths.begin(), track_lengths.end(), std::greater<>());

  NodeHashMap<image_t, size_t> tracks_per_image;
  size_t images_left = image_id_to_keypoints.size();
  const size_t max_num_tracks =
      static_cast<size_t>(options.keep_max_num_tracks);
  for (const auto& [track_length, point3D_id] : track_lengths) {
    // Stop once the global track budget is exhausted. As tracks are sorted by
    // decreasing length, this keeps the longest tracks and bounds memory usage.
    if (reconstruction_->NumPoints3D() >= max_num_tracks) break;

    auto& point3D = candidate_points3D.at(point3D_id);

    // Check if any image in this track still needs more observations.
    const bool should_add = std::any_of(
        point3D.track.Elements().begin(),
        point3D.track.Elements().end(),
        [&](const auto& obs) {
          return tracks_per_image[obs.image_id] <=
                 static_cast<size_t>(options.track_required_tracks_per_view);
        });
    if (!should_add) continue;

    // Update image counts.
    for (const auto& obs : point3D.track.Elements()) {
      auto& count = tracks_per_image[obs.image_id];
      if (count == static_cast<size_t>(options.track_required_tracks_per_view))
        --images_left;
      ++count;
    }

    // Add track after updating counts so we can move.
    reconstruction_->AddPoint3D(point3D_id, std::move(point3D));

    if (images_left == 0) break;
  }

  LOG(INFO) << "Before filtering: " << candidate_points3D.size()
            << ", after filtering: " << reconstruction_->NumPoints3D();
}

bool GlobalMapper::GlobalPositioning(
    const GlobalPositionerOptions& options,
    double max_angular_reproj_error_deg,
    double max_normalized_reproj_error,
    double min_tri_angle_deg,
    const std::optional<GlobalPositioningImuOptions>& imu_options) {
  imu_states_.clear();
  imu_gravity_direction_.setZero();
  imu_global_positioning_summary_ = GlobalPositioningImuSummary();
  if (imu_options.has_value() && !imu_edges_.empty()) {
    if (!RunGlobalPositioningWithImu(options,
                                     *imu_options,
                                     *pose_graph_,
                                     imu_edges_,
                                     *reconstruction_,
                                     &imu_states_,
                                     &imu_global_positioning_summary_)) {
      LOG(ERROR) << "Global positioning with IMU failed";
      imu_states_.clear();
      return false;
    }
    imu_gravity_direction_ = imu_global_positioning_summary_.gravity_direction;
  } else if (!RunGlobalPositioning(options, *pose_graph_, *reconstruction_)) {
    return false;
  }

  // Filter tracks based on the estimation
  ObservationManager obs_manager(*reconstruction_);

  // First pass: use relaxed threshold (2x) for cameras without prior focal.
  obs_manager.FilterPoints3DWithLargeReprojectionError(
      2.0 * max_angular_reproj_error_deg,
      reconstruction_->Point3DIds(),
      ReprojectionErrorType::ANGULAR);

  // Second pass: apply strict threshold for cameras with prior focal length.
  const double max_angular_error_rad = DegToRad(max_angular_reproj_error_deg);
  std::vector<std::pair<image_t, point2D_t>> obs_to_delete;
  for (const auto point3D_id : reconstruction_->Point3DIds()) {
    if (!reconstruction_->ExistsPoint3D(point3D_id)) {
      continue;
    }
    const auto& point3D = reconstruction_->Point3D(point3D_id);
    for (const auto& track_el : point3D.track.Elements()) {
      const auto& image = reconstruction_->Image(track_el.image_id);
      const auto& camera = *image.CameraPtr();
      if (!camera.HasPriorFocalLength()) {
        continue;
      }
      const auto& point2D = image.Point2D(track_el.point2D_idx);
      const double error = CalculateAngularReprojectionError(
          point2D.xy, point3D.xyz, image.CamFromWorld(), camera);
      if (error > max_angular_error_rad) {
        obs_to_delete.emplace_back(track_el.image_id, track_el.point2D_idx);
      }
    }
  }
  for (const auto& [image_id, point2D_idx] : obs_to_delete) {
    if (reconstruction_->Image(image_id).Point2D(point2D_idx).HasPoint3D()) {
      obs_manager.DeleteObservation(image_id, point2D_idx);
    }
  }

  // Filter tracks based on triangulation angle and reprojection error
  obs_manager.FilterPoints3DWithSmallTriangulationAngle(
      min_tri_angle_deg, reconstruction_->Point3DIds());
  // Set the threshold to be larger to avoid removing too many tracks
  obs_manager.FilterPoints3DWithLargeReprojectionError(
      10 * max_normalized_reproj_error,
      reconstruction_->Point3DIds(),
      ReprojectionErrorType::NORMALIZED);

  // Normalize the structure for numerical stability, keeping a metric scale.
  // TODO: Skip normalization when position priors are used (similar to
  // incremental mapper's !HasMetricScale() condition).
  reconstruction_->Normalize(
      /*fixed_scale=*/reconstruction_->HasMetricScale());

  return true;
}

bool GlobalMapper::IterativeBundleAdjustment(
    const BundleAdjustmentOptions& options,
    double max_normalized_reproj_error,
    double min_tri_angle_deg,
    int num_iterations,
    bool skip_fixed_rotation_stage,
    bool skip_joint_optimization_stage,
    const std::function<bool()>& on_progress,
    const bool use_imu) {
  const BundleAdjustmentPriors priors = ImuBundleAdjustmentPriors(use_imu);
  for (int ite = 0; ite < num_iterations; ite++) {
    // Optional fixed-rotation stage: optimize positions only
    if (!skip_fixed_rotation_stage) {
      BundleAdjustmentOptions opts_position_only = options;
      opts_position_only.constant_rig_from_world_rotation = true;
      // Caspar's pose node is a single retracted Pose3 (rotation+
      // translation together) with no mechanism to hold rotation
      // constant while translation is free -- constant_rig_from_world_
      // rotation is silently ignored when backend == CASPAR.
      if (opts_position_only.backend == BundleAdjustmentBackend::CASPAR) {
        opts_position_only.backend = BundleAdjustmentBackend::CERES;
      }
      if (!RunBundleAdjustment(opts_position_only, *reconstruction_, priors)) {
        return false;
      }
      LOG(INFO) << "Global bundle adjustment iteration " << ite + 1 << " / "
                << num_iterations << ", fixed-rotation stage finished";
    }

    // Joint optimization stage: default BA
    if (!skip_joint_optimization_stage) {
      if (!RunBundleAdjustment(options, *reconstruction_, priors)) {
        return false;
      }
    }
    LOG(INFO) << "Global bundle adjustment iteration " << ite + 1 << " / "
              << num_iterations << " finished";

    // Normalize the structure for numerical stability, keeping a metric
    // scale.
    // TODO: Skip normalization when position priors are used (similar to
    // incremental mapper's !HasMetricScale() condition).
    reconstruction_->Normalize(
        /*fixed_scale=*/reconstruction_->HasMetricScale());

    // Report progress for this refinement iteration and stop early if
    // requested. The filter passes above leave point3D.error in normalized
    // units, so recompute it in pixels first to keep intermediate
    // visualizations consistent with the final reconstruction.
    if (on_progress) {
      reconstruction_->UpdatePoint3DErrors();
      if (on_progress()) {
        break;
      }
    }

    // Filter tracks based on the estimation
    // For the filtering, in each round, the criteria for outlier is
    // tightened. If only few tracks are changed, no need to start bundle
    // adjustment right away. Instead, use a more strict criteria to filter
    LOG(INFO) << "Filtering tracks by reprojection ...";

    ObservationManager obs_manager(*reconstruction_);
    bool status = true;
    size_t filtered_num = 0;
    while (status && ite < num_iterations) {
      double scaling = std::max(3 - ite, 1);
      filtered_num += obs_manager.FilterPoints3DWithLargeReprojectionError(
          scaling * max_normalized_reproj_error,
          reconstruction_->Point3DIds(),
          ReprojectionErrorType::NORMALIZED);

      if (filtered_num > 1e-3 * reconstruction_->NumPoints3D()) {
        status = false;
      } else {
        ite++;
      }
    }
    if (status) {
      LOG(INFO) << "fewer than 0.1% tracks are filtered, stop the iteration.";
      break;
    }
  }

  // Filter tracks based on the estimation
  LOG(INFO) << "Filtering tracks by reprojection ...";
  {
    ObservationManager obs_manager(*reconstruction_);
    obs_manager.FilterPoints3DWithLargeReprojectionError(
        max_normalized_reproj_error,
        reconstruction_->Point3DIds(),
        ReprojectionErrorType::NORMALIZED);
    obs_manager.FilterPoints3DWithSmallTriangulationAngle(
        min_tri_angle_deg, reconstruction_->Point3DIds());
  }

  return true;
}

bool GlobalMapper::IterativeRetriangulateAndRefine(
    const IncrementalTriangulator::Options& options,
    const BundleAdjustmentOptions& ba_options,
    double max_normalized_reproj_error,
    double min_tri_angle_deg,
    const bool use_imu,
    const int imu_num_refinements) {
  const BundleAdjustmentPriors priors = ImuBundleAdjustmentPriors(use_imu);

  // Delete all existing 3D points and re-establish 2D-3D correspondences.
  reconstruction_->DeleteAllPoints2DAndPoints3D();

  // Initialize mapper.
  IncrementalMapper mapper(database_cache_);
  mapper.BeginReconstruction(reconstruction_);

  // Triangulate all registered images.
  for (const auto image_id : reconstruction_->RegImageIds()) {
    mapper.TriangulateImage(options, image_id);
  }

  // Iterative global refinement.
  IncrementalMapper::Options mapper_options;
  mapper_options.random_seed = options.random_seed;
  constexpr int kMaxNumRefinements = 5;
  constexpr double kMaxRefinementChange = 0.0005;
  if (priors.imu.IsSet() && imu_num_refinements > 0) {
    // As IncrementalMapper::IterativeGlobalRefinement, but with bundle
    // adjustments of the poses, structure and IMU instead of the points only.
    mapper.CompleteAndMergeTracks(options);
    mapper.Retriangulate(options);
    for (int i = 0; i < imu_num_refinements; ++i) {
      const size_t num_observations = reconstruction_->ComputeNumObservations();
      if (!RunBundleAdjustment(ba_options, *reconstruction_, priors)) {
        return false;
      }
      size_t num_changed_observations = mapper.CompleteAndMergeTracks(options);
      num_changed_observations += mapper.FilterPoints(mapper_options);
      const double changed =
          num_observations == 0
              ? 0
              : static_cast<double>(num_changed_observations) /
                    num_observations;
      VLOG(1) << "=> Changed observations: " << changed;
      if (changed < kMaxRefinementChange) {
        break;
      }
    }
    mapper.ClearModifiedPoints3D();
  } else {
    mapper.IterativeGlobalRefinement(
        kMaxNumRefinements,
        kMaxRefinementChange,
        mapper_options,
        RefinementBundleAdjustmentOptions(ba_options),
        options,
        /*normalize_reconstruction=*/false);
  }

  mapper.EndReconstruction(/*discard=*/false);

  // Final filtering and bundle adjustment.
  ObservationManager obs_manager(*reconstruction_);
  obs_manager.FilterPoints3DWithLargeReprojectionError(
      max_normalized_reproj_error,
      reconstruction_->Point3DIds(),
      ReprojectionErrorType::NORMALIZED);

  if (!RunBundleAdjustment(ba_options, *reconstruction_, priors)) {
    return false;
  }

  obs_manager.FilterPoints3DWithLargeReprojectionError(
      max_normalized_reproj_error,
      reconstruction_->Point3DIds(),
      ReprojectionErrorType::NORMALIZED);

  if (!RunBundleAdjustment(ba_options, *reconstruction_, priors)) {
    return false;
  }

  // Normalize the structure for numerical stability, keeping a metric scale.
  // TODO: Skip normalization when position priors are used (similar to
  // incremental mapper's !HasMetricScale() condition).
  reconstruction_->Normalize(
      /*fixed_scale=*/reconstruction_->HasMetricScale());

  obs_manager.FilterPoints3DWithLargeReprojectionError(
      max_normalized_reproj_error,
      reconstruction_->Point3DIds(),
      ReprojectionErrorType::NORMALIZED);
  obs_manager.FilterPoints3DWithSmallTriangulationAngle(
      min_tri_angle_deg, reconstruction_->Point3DIds());

  return true;
}

bool GlobalMapper::Solve(const GlobalMapperOptions& options,
                         const std::function<bool()>& on_progress) {
  THROW_CHECK_NOTNULL(reconstruction_);
  THROW_CHECK_NOTNULL(pose_graph_);

  if (pose_graph_->Empty()) {
    LOG(ERROR) << "Cannot continue with empty pose graph";
    return false;
  }

  // Reports the current reconstruction and returns whether a stop was
  // requested. Point errors are recomputed in pixels before reporting because
  // the preceding filter passes leave point3D.error in normalized units, which
  // would otherwise make intermediate visualizations inconsistent with the
  // final reconstruction.
  const auto report_and_check_stop = [&]() {
    if (!on_progress) {
      return false;
    }
    reconstruction_->UpdatePoint3DErrors();
    return on_progress();
  };

  const bool use_imu = options.use_imu && database_cache_->NumImuData() > 0;
  if (use_imu) {
    PreintegrateImu(options.imu_preintegration, options.imu_state_time_step);
  } else {
    imu_edges_.clear();
  }

  // Run rotation averaging
  if (!options.skip_rotation_averaging) {
    LOG_HEADING1("Running rotation averaging");
    Timer run_timer;
    run_timer.Start();
    if (!RotationAveraging(
            options.RotationAveraging(),
            use_imu ? options.imu_rotation_averaging_weight : 0.0)) {
      return false;
    }
    LOG(INFO) << "Rotation averaging done in " << run_timer.ElapsedSeconds()
              << " seconds";
  }

  // Track establishment and selection
  if (!options.skip_track_establishment) {
    LOG_HEADING1("Running track establishment");
    Timer run_timer;
    run_timer.Start();
    EstablishTracks(options);
    LOG(INFO) << "Track establishment done in " << run_timer.ElapsedSeconds()
              << " seconds";
  }

  // Global positioning
  if (!options.skip_global_positioning) {
    LOG_HEADING1("Running global positioning");
    Timer run_timer;
    run_timer.Start();
    if (!GlobalPositioning(
            options.GlobalPositioning(),
            options.max_angular_reproj_error_deg,
            options.max_normalized_reproj_error,
            options.min_tri_angle_deg,
            use_imu ? std::make_optional(options.imu_global_positioning)
                    : std::nullopt)) {
      return false;
    }
    LOG(INFO) << "Global positioning done in " << run_timer.ElapsedSeconds()
              << " seconds";

    // Report the first 3D view after global positioning and stop early if
    // requested.
    if (report_and_check_stop()) {
      return true;
    }
  }

  // Bundle adjustment and retriangulation without the IMU change the scale of
  // the reconstruction, so the metric scale and the IMU states of global
  // positioning with IMU no longer hold afterwards.
  const bool use_imu_in_bundle_adjustment =
      use_imu && options.use_imu_in_bundle_adjustment;
  if (!imu_states_.empty() && !use_imu_in_bundle_adjustment &&
      (!options.skip_bundle_adjustment || !options.skip_retriangulation)) {
    reconstruction_->SetHasMetricScale(false);
    imu_states_.clear();
  }

  // Bundle adjustment
  if (!options.skip_bundle_adjustment) {
    LOG_HEADING1("Running iterative bundle adjustment");
    Timer run_timer;
    run_timer.Start();
    if (!IterativeBundleAdjustment(options.BundleAdjustment(),
                                   options.max_normalized_reproj_error,
                                   options.min_tri_angle_deg,
                                   options.ba_num_iterations,
                                   options.ba_skip_fixed_rotation_stage,
                                   options.ba_skip_joint_optimization_stage,
                                   on_progress,
                                   use_imu_in_bundle_adjustment)) {
      return false;
    }
    LOG(INFO) << "Iterative bundle adjustment done in "
              << run_timer.ElapsedSeconds() << " seconds";
  }

  // Retriangulation
  if (!options.skip_retriangulation) {
    LOG_HEADING1("Running iterative retriangulation and refinement");
    Timer run_timer;
    run_timer.Start();
    if (!IterativeRetriangulateAndRefine(
            options.Retriangulation(),
            options.BundleAdjustment(),
            options.max_normalized_reproj_error,
            options.min_tri_angle_deg,
            use_imu_in_bundle_adjustment,
            options.imu_retriangulation_num_refinements)) {
      return false;
    }
    LOG(INFO) << "Iterative retriangulation and refinement done in "
              << run_timer.ElapsedSeconds() << " seconds";

    // Report the result after retriangulation and stop early if requested.
    if (report_and_check_stop()) {
      return true;
    }
  }

  // Filter passes here use NORMALIZED/ANGULAR error, so point3D.error is
  // left in non-pixel units. Recompute in pixels for consistent reporting
  // in model_analyzer.
  reconstruction_->UpdatePoint3DErrors();

  return true;
}

}  // namespace colmap
