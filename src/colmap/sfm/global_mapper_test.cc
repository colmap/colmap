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

TEST(GlobalMapperOptions, CameraBoundsPropagateToRetriangulation) {
  GlobalMapperOptions options;
  options.bundle_adjustment.camera_bounds.min_focal_length_ratio = 0.25;
  options.bundle_adjustment.camera_bounds.max_focal_length_ratio = 4.0;
  options.bundle_adjustment.camera_bounds.max_extra_param = 0.5;

  // Disabled bounds leave retriangulation thresholds untouched.
  const IncrementalTriangulator::Options unbounded = options.Retriangulation();
  EXPECT_DOUBLE_EQ(unbounded.min_focal_length_ratio,
                   options.retriangulation.min_focal_length_ratio);
  EXPECT_DOUBLE_EQ(unbounded.max_focal_length_ratio,
                   options.retriangulation.max_focal_length_ratio);
  EXPECT_DOUBLE_EQ(unbounded.max_extra_param,
                   options.retriangulation.max_extra_param);

  // Enabled bounds synchronize retriangulation thresholds with BA bounds.
  options.bundle_adjustment.camera_bounds.enabled = true;
  const IncrementalTriangulator::Options bounded = options.Retriangulation();
  EXPECT_DOUBLE_EQ(bounded.min_focal_length_ratio, 0.25);
  EXPECT_DOUBLE_EQ(bounded.max_focal_length_ratio, 4.0);
  EXPECT_DOUBLE_EQ(bounded.max_extra_param, 0.5);
}

TEST(GlobalMapper, CameraFocalPriorAnchoredToDatabaseCache) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 5;
  synthetic_options.num_points3D = 50;
  synthetic_options.camera_has_prior_focal_length = true;
  SynthesizeDataset(synthetic_options, &gt_reconstruction, database.get());
  // Set the database camera prior focal length to differ from the noiseless
  // ground truth so that a tight prior must pull optimization away from GT
  // toward the database_cache anchor.
  Camera db_camera = database->ReadCamera(1);
  const double prior_focal = db_camera.FocalLength() * 1.15;
  db_camera.params[0] = prior_focal;
  database->UpdateCamera(db_camera);
  const auto database_cache = CreateDatabaseCache(*database);
  ASSERT_TRUE(database_cache->Camera(1).HasPriorFocalLength());

  auto reconstruction = std::make_shared<Reconstruction>(gt_reconstruction);

  GlobalMapper global_mapper(database_cache);
  global_mapper.BeginReconstruction(reconstruction);

  BundleAdjustmentOptions ba_options;
  ba_options.print_summary = false;
  ba_options.camera_prior.focal_length_stddev = 1e-4;
  ASSERT_TRUE(global_mapper.IterativeBundleAdjustment(
      ba_options,
      /*max_normalized_reproj_error=*/1e-2,
      /*min_tri_angle_deg=*/1.0,
      /*num_iterations=*/1,
      /*skip_fixed_rotation_stage=*/true,
      /*skip_joint_optimization_stage=*/false));
  EXPECT_NEAR(reconstruction->Camera(1).FocalLength(), prior_focal, 2.0);
}

}  // namespace
}  // namespace colmap
