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

TEST(GlobalMapper, KeypointScalesWireIntoBAAndRetriangulation) {
  auto run_stage4_and_5 = [](float keypoint_scale) {
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    Reconstruction gt_reconstruction;
    SyntheticDatasetOptions synthetic_options;
    synthetic_options.num_rigs = 1;
    synthetic_options.num_cameras_per_rig = 1;
    synthetic_options.num_frames_per_rig = 6;
    synthetic_options.num_points3D = 20;
    SynthesizeDataset(synthetic_options, &gt_reconstruction, database.get());

    const point3D_t point3D_id = gt_reconstruction.Points3D().begin()->first;
    const TrackElement target_el =
        gt_reconstruction.Point3D(point3D_id).track.Element(0);
    // Perturb one keypoint by 6px in both DB and reconstruction: exceeds
    // max_reproj_error=3.0 at unit scale, but accepted at scale=4.0 (12px).
    for (const auto& [image_id, image] : gt_reconstruction.Images()) {
      FeatureKeypoints keypoints = database->ReadKeypoints(image_id);
      for (auto& kp : keypoints) {
        kp.a11 = keypoint_scale;
        kp.a12 = 0.0f;
        kp.a21 = 0.0f;
        kp.a22 = keypoint_scale;
      }
      if (image_id == target_el.image_id) {
        keypoints[target_el.point2D_idx].x += 6.0f;
      }
      database->UpdateKeypoints(image_id, keypoints);
    }
    gt_reconstruction.Image(target_el.image_id)
        .Point2D(target_el.point2D_idx)
        .xy.x() += 6.0;

    auto cache = CreateDatabaseCache(*database);
    auto reconstruction = std::make_shared<Reconstruction>(gt_reconstruction);
    GlobalMapper mapper(cache);
    mapper.BeginReconstruction(reconstruction);

    GlobalMapperOptions options;
    options.bundle_adjustment.refine_focal_length = false;
    options.bundle_adjustment.refine_extra_params = false;
    options.bundle_adjustment.refine_rig_from_world = false;
    options.random_seed = 0;

    EXPECT_TRUE(
        mapper.IterativeBundleAdjustment(options.BundleAdjustment(),
                                         options.max_reproj_error,
                                         /*min_tri_angle_deg=*/0.0,
                                         /*num_iterations=*/1,
                                         /*skip_fixed_rotation_stage=*/true));
    const bool kept_after_ba = reconstruction->Image(target_el.image_id)
                                   .Point2D(target_el.point2D_idx)
                                   .HasPoint3D();

    EXPECT_TRUE(
        mapper.IterativeRetriangulateAndRefine(options.Retriangulation(),
                                               options.BundleAdjustment(),
                                               options.max_reproj_error,
                                               /*min_tri_angle_deg=*/0.0));
    const bool kept_after_retri = reconstruction->Image(target_el.image_id)
                                      .Point2D(target_el.point2D_idx)
                                      .HasPoint3D();
    return std::make_pair(kept_after_ba, kept_after_retri);
  };

  EXPECT_EQ(run_stage4_and_5(/*keypoint_scale=*/1.0f),
            std::make_pair(false, false));
  EXPECT_EQ(run_stage4_and_5(/*keypoint_scale=*/4.0f),
            std::make_pair(true, true));
}

}  // namespace
}  // namespace colmap
