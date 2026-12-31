// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/global_mapper.h"

#include "colmap/estimators/bundle_adjustment_caspar.h"
#include "colmap/estimators/rotation_averaging.h"
#include "colmap/estimators/rotation_averaging_ceres.h"
#include "colmap/scene/projection.h"
#include "colmap/sfm/incremental_mapper.h"
#include "colmap/sfm/observation_manager.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/logging.h"
#include "colmap/util/misc.h"
#include "colmap/util/timer.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>

namespace colmap {
namespace {

bool RunBundleAdjustment(const BundleAdjustmentOptions& options,
                         Reconstruction& reconstruction) {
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

  auto ba = CreateDefaultBundleAdjuster(options, ba_config, reconstruction);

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

template <typename IndexT>
struct RawTracksCSR {
  std::vector<IndexT> offsets;
  std::vector<std::pair<uint32_t, point2D_t>> obs;
};

inline uint64_t MixTrackTieBreakKey(image_t image_id, point2D_t point2D_idx) {
  uint64_t x = (static_cast<uint64_t>(image_id) << 32) |
               static_cast<uint64_t>(point2D_idx);
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Groups matched observations into connected components stored in CSR order.
// Observations are scattered in ascending (image_idx, point2D_idx) order so
// same-image observations are contiguous within every component.
template <typename IndexT>
RawTracksCSR<IndexT> BuildRawTracksCSR(
    const FlatHashMap<image_t, uint32_t>& image_id_to_idx,
    const std::vector<const std::vector<Point2D>*>& image_points,
    const std::vector<int64_t>& image_offsets,
    const PoseGraph& pose_graph,
    const CorrespondenceGraph& corr_graph) {
  const uint32_t num_reg_images = static_cast<uint32_t>(image_points.size());
  const IndexT total_obs = static_cast<IndexT>(image_offsets.back());

  // Flat negative-size union-find over dense observation indices:
  //   parent[i] >= 0  -> parent index
  //   parent[i] == -1 -> unmatched singleton
  //   parent[i] <= -2 -> root of component of size (-parent[i])
  std::vector<IndexT> parent(static_cast<size_t>(total_obs), -1);
  auto find_root = [&parent](IndexT x) {
    while (parent[x] >= 0) {
      const IndexT p = parent[x];
      if (parent[p] >= 0) {
        parent[x] = parent[p];
      }
      x = p;
    }
    return x;
  };

  FeatureMatches matches;
  for (const auto& [pair_id, edge] : pose_graph.ValidEdges()) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const auto it1 = image_id_to_idx.find(image_id1);
    const auto it2 = image_id_to_idx.find(image_id2);
    THROW_CHECK(it1 != image_id_to_idx.end())
        << "Missing keypoints for image " << image_id1;
    THROW_CHECK(it2 != image_id_to_idx.end())
        << "Missing keypoints for image " << image_id2;

    const uint32_t idx1 = it1->second;
    const uint32_t idx2 = it2->second;
    const IndexT off1 = static_cast<IndexT>(image_offsets[idx1]);
    const IndexT off2 = static_cast<IndexT>(image_offsets[idx2]);
    const size_t num_pts1 = image_points[idx1]->size();
    const size_t num_pts2 = image_points[idx2]->size();

    corr_graph.ExtractMatchesBetweenImages(image_id1, image_id2, matches);
    for (const auto& match : matches) {
      THROW_CHECK_LT(match.point2D_idx1, num_pts1);
      THROW_CHECK_LT(match.point2D_idx2, num_pts2);
      IndexT root1 = find_root(off1 + static_cast<IndexT>(match.point2D_idx1));
      IndexT root2 = find_root(off2 + static_cast<IndexT>(match.point2D_idx2));
      if (root1 == root2) {
        continue;
      }
      if (parent[root1] > parent[root2]) {
        std::swap(root1, root2);
      }
      parent[root1] += parent[root2];
      parent[root2] = root1;
    }
  }

  // Assign contiguous CSR ranges to every connected component of size >= 2.
  // Overwrite each root's negative size with -(track_idx + 2) so find_root
  // still terminates at the root and resolves track_idx in O(1).
  RawTracksCSR<IndexT> csr;
  IndexT total_matched_obs = 0;
  IndexT num_raw_tracks = 0;
  for (IndexT obs = 0; obs < total_obs; ++obs) {
    if (parent[obs] < -1) {
      const IndexT comp_size = -parent[obs];
      csr.offsets.push_back(total_matched_obs);
      total_matched_obs += comp_size;
      parent[obs] = -(num_raw_tracks + 2);
      ++num_raw_tracks;
    }
  }
  csr.offsets.push_back(total_matched_obs);

  LOG(INFO) << "Established " << num_raw_tracks << " tracks from "
            << total_matched_obs << " observations";

  if (num_raw_tracks == 0) {
    return csr;
  }

  std::vector<IndexT> write_cursor(csr.offsets.begin(), csr.offsets.end() - 1);
  csr.obs.resize(static_cast<size_t>(total_matched_obs));
  for (uint32_t img_idx = 0; img_idx < num_reg_images; ++img_idx) {
    const IndexT base = static_cast<IndexT>(image_offsets[img_idx]);
    const point2D_t num_pts =
        static_cast<point2D_t>(image_points[img_idx]->size());
    for (point2D_t pt_idx = 0; pt_idx < num_pts; ++pt_idx) {
      const IndexT obs = base + static_cast<IndexT>(pt_idx);
      if (parent[obs] == -1) {
        continue;
      }
      const IndexT root = find_root(obs);
      const IndexT track_idx = -(parent[root] + 2);
      csr.obs[write_cursor[track_idx]++] = {img_idx, pt_idx};
    }
  }

  return csr;
}

template <typename IndexT>
void EstablishTracksImpl(
    const GlobalMapperOptions& options,
    const std::vector<image_t>& reg_image_ids,
    const FlatHashMap<image_t, uint32_t>& image_id_to_idx,
    const std::vector<const std::vector<Point2D>*>& image_points,
    const std::vector<int64_t>& image_offsets,
    const PoseGraph& pose_graph,
    const CorrespondenceGraph& corr_graph,
    Reconstruction& reconstruction) {
  // Scope union-find and staging buffers inside BuildRawTracksCSR so they are
  // freed before bucketing and materializing Point3D tracks.
  const RawTracksCSR<IndexT> csr = BuildRawTracksCSR<IndexT>(
      image_id_to_idx, image_points, image_offsets, pose_graph, corr_graph);
  const IndexT num_raw_tracks = static_cast<IndexT>(csr.offsets.size() - 1);

  // Validate intra-image consistency and view-count bounds, then bucket valid
  // tracks by length for O(M) descending-length traversal without std::sort.
  const double sq_threshold = options.track_intra_image_consistency_threshold *
                              options.track_intra_image_consistency_threshold;
  const size_t min_views =
      static_cast<size_t>(options.track_min_num_views_per_track);
  const size_t max_views =
      static_cast<size_t>(options.track_max_num_views_per_track);

  std::vector<std::vector<IndexT>> length_buckets;
  size_t num_valid_tracks = 0;
  size_t discarded_counter = 0;

  for (IndexT track_idx = 0; track_idx < num_raw_tracks; ++track_idx) {
    const IndexT begin = csr.offsets[track_idx];
    const IndexT end = csr.offsets[track_idx + 1];
    IndexT run_start = begin;
    size_t num_images = 1;
    bool is_consistent = true;

    for (IndexT k = begin + 1; k < end; ++k) {
      const uint32_t img_idx = csr.obs[k].first;
      if (img_idx != csr.obs[run_start].first) {
        ++num_images;
        run_start = k;
        continue;
      }
      const auto& points = *image_points[img_idx];
      const Eigen::Vector2d& xy = points[csr.obs[k].second].xy;
      for (IndexT j = run_start; j < k; ++j) {
        if ((points[csr.obs[j].second].xy - xy).squaredNorm() > sq_threshold) {
          is_consistent = false;
          ++discarded_counter;
          break;
        }
      }
      if (!is_consistent) {
        break;
      }
    }

    if (!is_consistent || num_images < min_views || num_images > max_views) {
      continue;
    }

    const size_t track_len = static_cast<size_t>(end - begin);
    if (track_len >= length_buckets.size()) {
      length_buckets.resize(track_len + 1);
    }
    length_buckets[track_len].push_back(track_idx);
    ++num_valid_tracks;
  }

  LOG(INFO) << "Kept " << num_valid_tracks << " tracks, discarded "
            << discarded_counter << " due to inconsistency";

  // Select tracks in order of decreasing length until every view meets its
  // track quota or the global track budget is reached.
  const uint32_t num_reg_images = static_cast<uint32_t>(reg_image_ids.size());
  std::vector<size_t> tracks_per_image(num_reg_images, 0);
  size_t images_left = num_reg_images;
  const size_t max_num_tracks =
      static_cast<size_t>(options.keep_max_num_tracks);
  const size_t required_tracks_per_view =
      static_cast<size_t>(options.track_required_tracks_per_view);
  point3D_t next_point3D_id = 0;

  for (size_t track_len = length_buckets.size();
       track_len-- > 0 && reconstruction.NumPoints3D() < max_num_tracks &&
       images_left > 0;) {
    auto& bucket = length_buckets[track_len];
    if (bucket.empty()) {
      continue;
    }

    // When a budget or per-view quota can cut through an equal-length bucket,
    // break ties by a deterministic hash of each track's canonical first
    // observation so selection is uniformly distributed across all views and
    // independent of union-find representative order.
    const size_t remaining_budget =
        max_num_tracks - reconstruction.NumPoints3D();
    const bool may_cut_bucket =
        bucket.size() > remaining_budget ||
        required_tracks_per_view <
            static_cast<size_t>(std::numeric_limits<int>::max());
    if (may_cut_bucket && bucket.size() > 1) {
      std::sort(bucket.begin(), bucket.end(), [&](IndexT a, IndexT b) {
        const auto [img_a, pt_a] = csr.obs[csr.offsets[a]];
        const auto [img_b, pt_b] = csr.obs[csr.offsets[b]];
        const uint64_t hash_a = MixTrackTieBreakKey(reg_image_ids[img_a], pt_a);
        const uint64_t hash_b = MixTrackTieBreakKey(reg_image_ids[img_b], pt_b);
        if (hash_a != hash_b) {
          return hash_a < hash_b;
        }
        return std::tie(img_a, pt_a) < std::tie(img_b, pt_b);
      });
    }

    for (const IndexT track_idx : bucket) {
      if (reconstruction.NumPoints3D() >= max_num_tracks || images_left == 0) {
        break;
      }

      const IndexT begin = csr.offsets[track_idx];
      const IndexT end = csr.offsets[track_idx + 1];

      bool should_add = false;
      for (IndexT k = begin; k < end; ++k) {
        if (tracks_per_image[csr.obs[k].first] <= required_tracks_per_view) {
          should_add = true;
          break;
        }
      }
      if (!should_add) {
        continue;
      }

      Point3D point3D;
      point3D.track.Reserve(track_len);
      for (IndexT k = begin; k < end; ++k) {
        const auto [img_idx, pt_idx] = csr.obs[k];
        auto& count = tracks_per_image[img_idx];
        if (count == required_tracks_per_view) {
          --images_left;
        }
        ++count;
        point3D.track.AddElement(reg_image_ids[img_idx], pt_idx);
      }

      reconstruction.AddPoint3D(next_point3D_id++, std::move(point3D));
    }
  }

  LOG(INFO) << "Before filtering: " << num_valid_tracks
            << ", after filtering: " << reconstruction.NumPoints3D();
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

IncrementalTriangulator::Options GlobalMapperOptions::Retriangulation(
    const class Reconstruction* reconstruction) const {
  IncrementalTriangulator::Options opts = retriangulation;
  const CameraParamBoundsMode mode = bundle_adjustment.camera_bounds.mode;
  const bool sync_bounds =
      mode == CameraParamBoundsMode::ON ||
      (mode == CameraParamBoundsMode::AUTO && reconstruction != nullptr &&
       std::any_of(reconstruction->Cameras().begin(),
                   reconstruction->Cameras().end(),
                   [mode](const auto& item) {
                     return ShouldBoundCameraParams(mode, item.second.model_id);
                   }));
  if (sync_bounds) {
    opts.min_focal_length_ratio =
        bundle_adjustment.camera_bounds.min_focal_length_ratio;
    opts.max_focal_length_ratio =
        bundle_adjustment.camera_bounds.max_focal_length_ratio;
    opts.max_extra_param = bundle_adjustment.camera_bounds.max_extra_param;
  }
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

bool GlobalMapper::RotationAveraging(const RotationEstimatorOptions& options) {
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

  return true;
}

void GlobalMapper::EstablishTracks(const GlobalMapperOptions& options) {
  THROW_CHECK_EQ(reconstruction_->NumPoints3D(), 0);

  // Build deterministic dense image indexing and observation prefix sums.
  std::vector<image_t> reg_image_ids = reconstruction_->RegImageIds();
  std::sort(reg_image_ids.begin(), reg_image_ids.end());

  const uint32_t num_reg_images = static_cast<uint32_t>(reg_image_ids.size());
  FlatHashMap<image_t, uint32_t> image_id_to_idx;
  image_id_to_idx.reserve(num_reg_images);
  std::vector<const std::vector<Point2D>*> image_points;
  image_points.reserve(num_reg_images);
  std::vector<int64_t> image_offsets;
  image_offsets.reserve(num_reg_images + 1);
  image_offsets.push_back(0);

  for (uint32_t idx = 0; idx < num_reg_images; ++idx) {
    const image_t image_id = reg_image_ids[idx];
    image_id_to_idx.emplace(image_id, idx);
    const auto& points2D = reconstruction_->Image(image_id).Points2D();
    image_points.push_back(&points2D);
    image_offsets.push_back(image_offsets.back() +
                            static_cast<int64_t>(points2D.size()));
  }

  const auto corr_graph = database_cache_->CorrespondenceGraph();
  const auto establish = [&](auto index_tag) {
    EstablishTracksImpl<decltype(index_tag)>(options,
                                             reg_image_ids,
                                             image_id_to_idx,
                                             image_points,
                                             image_offsets,
                                             *pose_graph_,
                                             *corr_graph,
                                             *reconstruction_);
  };
  if (image_offsets.back() <= std::numeric_limits<int32_t>::max()) {
    establish(int32_t{});
  } else {
    establish(int64_t{});
  }
}

bool GlobalMapper::GlobalPositioning(const GlobalPositionerOptions& options,
                                     double max_angular_reproj_error_deg,
                                     double max_normalized_reproj_error,
                                     double min_tri_angle_deg) {
  if (!RunGlobalPositioning(options, *pose_graph_, *reconstruction_)) {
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

  // Normalize the structure for numerical stability.
  // TODO: Skip normalization when position priors are used (similar to
  // incremental mapper's !HasMetricScale() condition).
  reconstruction_->Normalize();

  return true;
}

bool GlobalMapper::IterativeBundleAdjustment(
    const BundleAdjustmentOptions& options,
    double max_normalized_reproj_error,
    double min_tri_angle_deg,
    int num_iterations,
    bool skip_fixed_rotation_stage,
    bool skip_joint_optimization_stage,
    const std::function<bool()>& on_progress) {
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
      if (!RunBundleAdjustment(opts_position_only, *reconstruction_)) {
        return false;
      }
      LOG(INFO) << "Global bundle adjustment iteration " << ite + 1 << " / "
                << num_iterations << ", fixed-rotation stage finished";
    }

    // Joint optimization stage: default BA
    if (!skip_joint_optimization_stage) {
      if (!RunBundleAdjustment(options, *reconstruction_)) {
        return false;
      }
    }
    LOG(INFO) << "Global bundle adjustment iteration " << ite + 1 << " / "
              << num_iterations << " finished";

    // Normalize the structure for numerical stability.
    // TODO: Skip normalization when position priors are used (similar to
    // incremental mapper's !HasMetricScale() condition).
    reconstruction_->Normalize();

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
    double min_tri_angle_deg) {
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
  mapper.IterativeGlobalRefinement(
      /*max_num_refinements=*/5,
      /*max_refinement_change=*/0.0005,
      mapper_options,
      RefinementBundleAdjustmentOptions(ba_options),
      options,
      /*normalize_reconstruction=*/false);

  mapper.EndReconstruction(/*discard=*/false);

  // Final filtering and bundle adjustment.
  ObservationManager obs_manager(*reconstruction_);
  obs_manager.FilterPoints3DWithLargeReprojectionError(
      max_normalized_reproj_error,
      reconstruction_->Point3DIds(),
      ReprojectionErrorType::NORMALIZED);

  if (!RunBundleAdjustment(ba_options, *reconstruction_)) {
    return false;
  }

  obs_manager.FilterPoints3DWithLargeReprojectionError(
      max_normalized_reproj_error,
      reconstruction_->Point3DIds(),
      ReprojectionErrorType::NORMALIZED);

  if (!RunBundleAdjustment(ba_options, *reconstruction_)) {
    return false;
  }

  // Normalize the structure for numerical stability.
  // TODO: Skip normalization when position priors are used (similar to
  // incremental mapper's !HasMetricScale() condition).
  reconstruction_->Normalize();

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

  // Run rotation averaging
  if (!options.skip_rotation_averaging) {
    LOG_HEADING1("Running rotation averaging");
    Timer run_timer;
    run_timer.Start();
    if (!RotationAveraging(options.RotationAveraging())) {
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
    if (!GlobalPositioning(options.GlobalPositioning(),
                           options.max_angular_reproj_error_deg,
                           options.max_normalized_reproj_error,
                           options.min_tri_angle_deg)) {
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
                                   on_progress)) {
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
            options.Retriangulation(reconstruction_.get()),
            options.BundleAdjustment(),
            options.max_normalized_reproj_error,
            options.min_tri_angle_deg)) {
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
