// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/global_mapper.h"

#include "colmap/scene/database_cache.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/testing.h"

#include <gtest/gtest.h>

namespace colmap {
namespace {

// TODO(jsch): Add tests for pose priors.

std::shared_ptr<DatabaseCache> CreateDatabaseCache(const Database& database) {
  DatabaseCache::Options options;
  return DatabaseCache::Create(database, options);
}

TEST(GlobalMapper, WithoutNoise) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction = std::make_shared<Reconstruction>();

  GlobalMapper global_mapper(CreateDatabaseCache(*database));
  global_mapper.BeginReconstruction(reconstruction);

  global_mapper.Solve(GlobalMapperOptions());

  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(GlobalMapper, WithoutNoiseWithNonTrivialKnownRig) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_translation_stddev =
      0.1;                                                         // No noise
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 5.;  // No noise
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction = std::make_shared<Reconstruction>();

  GlobalMapper global_mapper(CreateDatabaseCache(*database));
  global_mapper.BeginReconstruction(reconstruction);

  global_mapper.Solve(GlobalMapperOptions());

  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(GlobalMapper, WithoutNoiseWithNonTrivialUnknownRig) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 7;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.sensor_from_rig_translation_stddev =
      0.1;                                                         // No noise
  synthetic_dataset_options.sensor_from_rig_rotation_stddev = 5.;  // No noise

  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());

  auto reconstruction = std::make_shared<Reconstruction>();

  GlobalMapper global_mapper(CreateDatabaseCache(*database));
  global_mapper.BeginReconstruction(reconstruction);

  // Set the rig sensors to be unknown
  for (const auto& [rig_id, rig] : reconstruction->Rigs()) {
    for (const auto& [sensor_id, sensor] : rig.NonRefSensors()) {
      if (sensor.has_value()) {
        reconstruction->Rig(rig_id).ResetSensorFromRig(sensor_id);
      }
    }
  }

  global_mapper.Solve(GlobalMapperOptions());

  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-4));
}

TEST(GlobalMapper, WithNoiseAndOutliers) {
  const auto database_path = CreateTestDir() / "database.db";

  auto database = Database::Open(database_path);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.inlier_match_ratio = 0.7;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  SynthesizeNoise(synthetic_noise_options, &gt_reconstruction, database.get());

  const auto database_cache = CreateDatabaseCache(*database);
  for (const bool use_covariance : {false, true}) {
    SCOPED_TRACE(use_covariance);
    auto reconstruction = std::make_shared<Reconstruction>();
    GlobalMapper global_mapper(database_cache);
    global_mapper.BeginReconstruction(reconstruction);

    GlobalMapperOptions options;
    if (use_covariance) {
      options.rotation_averaging.backend = RotationAveragingBackend::CERES;
      options.rotation_averaging.reweighting =
          RotationAveragingReweighting::COVARIANCE;
    }
    global_mapper.Solve(options);

    EXPECT_THAT(gt_reconstruction,
                ReconstructionNear(*reconstruction,
                                   /*max_rotation_error_deg=*/1e-1,
                                   /*max_proj_center_error=*/1e-1,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.02));
  }
}

TEST(GlobalMapper, WithGivenPoseGraph) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 50;
  synthetic_dataset_options.two_view_geometry_has_relative_pose = true;
  SynthesizeDataset(
      synthetic_dataset_options, &gt_reconstruction, database.get());
  const auto database_cache = CreateDatabaseCache(*database);

  // The mapper uses the given pose graph instead of loading it from the
  // database: an image without valid edges is not reconstructed.
  PoseGraph pose_graph;
  pose_graph.Load(*database_cache->CorrespondenceGraph());
  constexpr image_t kIsolatedImageId = 1;
  for (const auto& [pair_id, edge] : pose_graph.Edges()) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    if (image_id1 == kIsolatedImageId || image_id2 == kIsolatedImageId) {
      pose_graph.SetInvalidEdge(pair_id);
    }
  }
  // Edges to images outside the database cache are dropped.
  constexpr image_t kUnknownImageId = 100;
  pose_graph.AddEdge(2, kUnknownImageId, PoseGraph::Edge(Rigid3d()));

  auto reconstruction = std::make_shared<Reconstruction>();
  GlobalMapper global_mapper(database_cache);
  global_mapper.BeginReconstruction(reconstruction, &pose_graph);
  ASSERT_TRUE(global_mapper.Solve(GlobalMapperOptions()));

  // The isolated image is not registered, and thus removed by the final
  // retriangulation, which tears down the reconstruction.
  EXPECT_FALSE(reconstruction->ExistsImage(kIsolatedImageId));
  EXPECT_EQ(reconstruction->NumRegImages(),
            gt_reconstruction.NumRegImages() - 1);
}

TEST(GlobalMapperOptions, RefineSensorFromRigPropagatesToSubOptions) {
  GlobalMapperOptions options;
  options.refine_sensor_from_rig = false;
  // Sub-options keep their own defaults (true) until accessed.
  EXPECT_TRUE(options.rotation_averaging.refine_sensor_from_rig);
  EXPECT_TRUE(options.global_positioning.refine_sensor_from_rig);
  EXPECT_TRUE(options.bundle_adjustment.refine_sensor_from_rig);
  // Accessors return resolved sub-options with the top-level flag applied.
  EXPECT_FALSE(options.RotationAveraging().refine_sensor_from_rig);
  EXPECT_FALSE(options.GlobalPositioning().refine_sensor_from_rig);
  EXPECT_FALSE(options.BundleAdjustment().refine_sensor_from_rig);
}

TEST(GlobalMapperOptions, RetriangulationSyncsCameraBoundsWhenEnabled) {
  GlobalMapperOptions options;
  options.retriangulation.min_focal_length_ratio = 0.2;
  options.retriangulation.max_focal_length_ratio = 5.0;
  options.retriangulation.max_extra_param = 1.5;
  options.bundle_adjustment.camera_bounds.min_focal_length_ratio = 0.05;
  options.bundle_adjustment.camera_bounds.max_focal_length_ratio = 20.0;
  options.bundle_adjustment.camera_bounds.max_extra_param = 3.0;

  // Under OFF and AUTO (without reconstruction context), user retriangulation
  // thresholds are preserved.
  for (const auto mode :
       {CameraParamBoundsMode::OFF, CameraParamBoundsMode::AUTO}) {
    options.bundle_adjustment.camera_bounds.mode = mode;
    const auto tri = options.Retriangulation();
    EXPECT_DOUBLE_EQ(tri.min_focal_length_ratio, 0.2);
    EXPECT_DOUBLE_EQ(tri.max_focal_length_ratio, 5.0);
    EXPECT_DOUBLE_EQ(tri.max_extra_param, 1.5);
  }

  // Under ON, Retriangulation() mirrors camera_bounds thresholds.
  options.bundle_adjustment.camera_bounds.mode = CameraParamBoundsMode::ON;
  const auto tri = options.Retriangulation();
  EXPECT_DOUBLE_EQ(tri.min_focal_length_ratio, 0.05);
  EXPECT_DOUBLE_EQ(tri.max_focal_length_ratio, 20.0);
  EXPECT_DOUBLE_EQ(tri.max_extra_param, 3.0);

  // Under AUTO with a reconstruction, sync only when a bounded camera (e.g.
  // EUCM) is present.
  options.bundle_adjustment.camera_bounds.mode = CameraParamBoundsMode::AUTO;
  Reconstruction recon_radial;
  recon_radial.AddCamera(Camera::CreateFromModelId(
      1, SimpleRadialCameraModel::model_id, 1000, 1024, 768));
  const auto tri_radial = options.Retriangulation(&recon_radial);
  EXPECT_DOUBLE_EQ(tri_radial.min_focal_length_ratio, 0.2);
  EXPECT_DOUBLE_EQ(tri_radial.max_focal_length_ratio, 5.0);
  EXPECT_DOUBLE_EQ(tri_radial.max_extra_param, 1.5);

  Reconstruction recon_eucm;
  recon_eucm.AddCamera(
      Camera::CreateFromModelId(1, EUCMCameraModel::model_id, 1000, 1024, 768));
  const auto tri_eucm = options.Retriangulation(&recon_eucm);
  EXPECT_DOUBLE_EQ(tri_eucm.min_focal_length_ratio, 0.05);
  EXPECT_DOUBLE_EQ(tri_eucm.max_focal_length_ratio, 20.0);
  EXPECT_DOUBLE_EQ(tri_eucm.max_extra_param, 3.0);
}

TEST(GlobalMapper, EstablishTracksFilteringAndSelection) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 500, 640, 480);
  const camera_t camera_id = database->WriteCamera(camera);

  Rig rig;
  rig.AddRefSensor(camera.SensorId());
  const rig_t rig_id = database->WriteRig(rig);

  // 4 images with 10 keypoints each:
  //   pt 0: matched across all 4 images (valid 4-view track)
  //   pt 1: matched across images 0, 1, 2 (valid 3-view track)
  //   pt 2: matched across images 0, 1, 2 AND linked to pt 3 in image 0 at
  //         distance 2 px (within threshold 5 px -> valid 3-view, 4-obs track)
  //   pt 4: matched across images 0, 1, 2 AND linked to pt 5 in image 0 at
  //         distance 20 px (exceeds threshold 5 px -> discarded)
  //   pt 6: matched only across images 0, 1 (below min_num_views=3 -> filtered)
  //   pt 7: matched across images 0, 1, 2 AND linked to pt 8 (dist 4 px) and
  //         pt 9 (dist 4 px from pt 8, 8 px from pt 7 -> pairwise check
  //         rejects the 3-obs same-image run at threshold 5 px)
  std::vector<image_t> image_ids;
  for (int i = 0; i < 4; ++i) {
    Image image;
    image.SetName("img" + std::to_string(i) + ".jpg");
    image.SetCameraId(camera_id);
    const image_t image_id = database->WriteImage(image);
    image_ids.push_back(image_id);

    Frame frame;
    frame.SetRigId(rig_id);
    frame.AddDataId(data_t(camera.SensorId(), image_id));
    database->WriteFrame(frame);

    FeatureKeypoints keypoints(10);
    keypoints[0] = FeatureKeypoint(10, 10);
    keypoints[1] = FeatureKeypoint(20, 20);
    keypoints[2] = FeatureKeypoint(30, 30);
    keypoints[3] = FeatureKeypoint(32, 30);  // 2 px from pt 2
    keypoints[4] = FeatureKeypoint(50, 50);
    keypoints[5] = FeatureKeypoint(70, 50);  // 20 px from pt 4
    keypoints[6] = FeatureKeypoint(90, 90);
    keypoints[7] = FeatureKeypoint(100, 10);
    keypoints[8] = FeatureKeypoint(104, 10);  // 4 px from pt 7
    keypoints[9] = FeatureKeypoint(108, 10);  // 4 px from pt 8, 8 px from pt 7
    database->WriteKeypoints(image_id, keypoints);
  }

  auto write_pair = [&](int a, int b, FeatureMatches matches) {
    TwoViewGeometry tvg;
    tvg.config = TwoViewGeometry::CALIBRATED;
    tvg.inlier_matches = std::move(matches);
    tvg.cam2_from_cam1 = Rigid3d();
    database->WriteTwoViewGeometry(image_ids[a], image_ids[b], tvg);
  };

  write_pair(0,
             1,
             {{0, 0},
              {1, 1},
              {2, 2},
              {3, 2},
              {4, 4},
              {5, 4},
              {6, 6},
              {7, 7},
              {8, 7},
              {9, 7}});
  write_pair(1, 2, {{0, 0}, {1, 1}, {2, 2}, {4, 4}, {7, 7}});
  write_pair(2, 3, {{0, 0}});

  const auto database_cache = CreateDatabaseCache(*database);

  auto run_establish = [&](const GlobalMapperOptions& options) {
    auto reconstruction = std::make_shared<Reconstruction>();
    GlobalMapper mapper(database_cache);
    mapper.BeginReconstruction(reconstruction);
    for (const auto& [frame_id, _] : reconstruction->Frames()) {
      reconstruction->Frame(frame_id).SetRigFromWorld(Rigid3d());
      reconstruction->RegisterFrame(frame_id);
    }
    mapper.EstablishTracks(options);
    EXPECT_TRUE(reconstruction->IsValid());
    return reconstruction;
  };

  auto extract_track_sets = [](const Reconstruction& rec) {
    std::set<std::set<std::pair<image_t, point2D_t>>> tracks;
    for (const auto& [point3D_id, p] : rec.Points3D()) {
      std::set<std::pair<image_t, point2D_t>> elems;
      for (const auto& el : p.track.Elements()) {
        elems.emplace(el.image_id, el.point2D_idx);
        EXPECT_EQ(rec.Image(el.image_id).Point2D(el.point2D_idx).point3D_id,
                  point3D_id);
      }
      tracks.insert(std::move(elems));
    }
    return tracks;
  };

  const std::set<std::pair<image_t, point2D_t>> expected_track0 = {
      {image_ids[0], 0},
      {image_ids[1], 0},
      {image_ids[2], 0},
      {image_ids[3], 0}};
  const std::set<std::pair<image_t, point2D_t>> expected_track1 = {
      {image_ids[0], 1}, {image_ids[1], 1}, {image_ids[2], 1}};
  const std::set<std::pair<image_t, point2D_t>> expected_track2 = {
      {image_ids[0], 2},
      {image_ids[0], 3},
      {image_ids[1], 2},
      {image_ids[2], 2}};

  GlobalMapperOptions options;
  options.track_intra_image_consistency_threshold = 5.0;
  options.track_min_num_views_per_track = 3;
  options.track_max_num_views_per_track = 10;

  // Verify exact membership: tracks 0, 1, 2 kept; tracks 4+5, 6, and 7+8+9
  // rejected.
  const auto rec_all = run_establish(options);
  EXPECT_EQ(extract_track_sets(*rec_all),
            (std::set<std::set<std::pair<image_t, point2D_t>>>{
                expected_track0, expected_track1, expected_track2}));

  // Respect keep_max_num_tracks: keeps the 2 longest tracks (length 4).
  GlobalMapperOptions capped = options;
  capped.keep_max_num_tracks = 2;
  EXPECT_EQ(extract_track_sets(*run_establish(capped)),
            (std::set<std::set<std::pair<image_t, point2D_t>>>{
                expected_track0, expected_track2}));

  // Respect keep_max_num_tracks == 1: keeps exactly one length-4 track.
  GlobalMapperOptions cap1 = options;
  cap1.keep_max_num_tracks = 1;
  const auto rec_cap1 = run_establish(cap1);
  ASSERT_EQ(rec_cap1->NumPoints3D(), 1);
  EXPECT_EQ(rec_cap1->Points3D().begin()->second.track.Length(), 4);

  // Respect track_max_num_views_per_track: excludes 4-view track 0.
  GlobalMapperOptions max3 = options;
  max3.track_max_num_views_per_track = 3;
  EXPECT_EQ(extract_track_sets(*run_establish(max3)),
            (std::set<std::set<std::pair<image_t, point2D_t>>>{
                expected_track1, expected_track2}));

  // Respect track_required_tracks_per_view == 0: once every image has 1
  // observation (count > 0), stop early (track 0 covers all 4 images).
  GlobalMapperOptions quota0 = options;
  quota0.track_required_tracks_per_view = 0;
  const auto rec_quota0 = run_establish(quota0);
  EXPECT_LE(rec_quota0->NumPoints3D(), 2);
  for (const image_t image_id : image_ids) {
    EXPECT_GE(rec_quota0->Image(image_id).NumPoints3D(), 1);
  }

  // Negative option compatibility (matches unsigned size_t cast semantics).
  GlobalMapperOptions neg_unlimited = options;
  neg_unlimited.track_max_num_views_per_track = -1;
  neg_unlimited.track_required_tracks_per_view = -1;
  neg_unlimited.keep_max_num_tracks = -1;
  EXPECT_EQ(run_establish(neg_unlimited)->NumPoints3D(), 3);

  GlobalMapperOptions neg_min = options;
  neg_min.track_min_num_views_per_track = -1;
  EXPECT_EQ(run_establish(neg_min)->NumPoints3D(), 0);
}

TEST(GlobalMapper, EstablishTracksEqualLengthTieBreakBalancesCoverage) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 500, 640, 480);
  const camera_t camera_id = database->WriteCamera(camera);

  Rig rig;
  rig.AddRefSensor(camera.SensorId());
  const rig_t rig_id = database->WriteRig(rig);

  // Two disjoint 3-view groups (images 0-2 and images 3-5) with 100 equal-
  // length 3-view tracks each. With keep_max_num_tracks = 100, hash tie-
  // breaking should give substantial coverage to both groups rather than
  // starving images 3-5.
  constexpr int kNumTracksPerGroup = 100;
  std::vector<image_t> image_ids;
  for (int i = 0; i < 6; ++i) {
    Image image;
    image.SetName("img" + std::to_string(i) + ".jpg");
    image.SetCameraId(camera_id);
    const image_t image_id = database->WriteImage(image);
    image_ids.push_back(image_id);

    Frame frame;
    frame.SetRigId(rig_id);
    frame.AddDataId(data_t(camera.SensorId(), image_id));
    database->WriteFrame(frame);

    FeatureKeypoints keypoints(kNumTracksPerGroup);
    for (int k = 0; k < kNumTracksPerGroup; ++k) {
      keypoints[k] = FeatureKeypoint(static_cast<float>(k), 0.0f);
    }
    database->WriteKeypoints(image_id, keypoints);
  }

  FeatureMatches identity_matches;
  identity_matches.reserve(kNumTracksPerGroup);
  for (point2D_t k = 0; k < kNumTracksPerGroup; ++k) {
    identity_matches.emplace_back(k, k);
  }
  auto write_pair = [&](int a, int b) {
    TwoViewGeometry tvg;
    tvg.config = TwoViewGeometry::CALIBRATED;
    tvg.inlier_matches = identity_matches;
    tvg.cam2_from_cam1 = Rigid3d();
    database->WriteTwoViewGeometry(image_ids[a], image_ids[b], tvg);
  };
  write_pair(0, 1);
  write_pair(1, 2);
  write_pair(3, 4);
  write_pair(4, 5);

  auto reconstruction = std::make_shared<Reconstruction>();
  GlobalMapper mapper(CreateDatabaseCache(*database));
  mapper.BeginReconstruction(reconstruction);
  for (const auto& [frame_id, _] : reconstruction->Frames()) {
    reconstruction->Frame(frame_id).SetRigFromWorld(Rigid3d());
    reconstruction->RegisterFrame(frame_id);
  }

  GlobalMapperOptions options;
  options.keep_max_num_tracks = kNumTracksPerGroup;
  mapper.EstablishTracks(options);

  EXPECT_EQ(reconstruction->NumPoints3D(), kNumTracksPerGroup);
  EXPECT_GT(reconstruction->Image(image_ids[0]).NumPoints3D(), 20);
  EXPECT_GT(reconstruction->Image(image_ids[3]).NumPoints3D(), 20);
}

}  // namespace
}  // namespace colmap
