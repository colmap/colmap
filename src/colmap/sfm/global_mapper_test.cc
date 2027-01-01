// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/global_mapper.h"

#include "colmap/estimators/imu_test_utils.h"
#include "colmap/math/math.h"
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

TEST(GlobalMapper, WithImu) {
  imu_testing::SyntheticImuSceneOptions scene_options;
  scene_options.duration = 8;
  scene_options.num_points = 1500;
  scene_options.pixel_noise = 0.5;
  const imu_testing::SyntheticImuScene scene =
      imu_testing::CreateSyntheticImuScene(scene_options);
  auto database = Database::Open(CreateTestDir() / "database.db");
  imu_testing::WriteSceneToDatabase(
      scene.gt, /*min_num_matches=*/20, *database);
  std::shared_ptr<DatabaseCache> database_cache =
      CreateDatabaseCache(*database);
  database_cache->AddImuData(scene.imu_data);

  GlobalMapperOptions options;
  options.random_seed = 1;
  options.imu_global_positioning.min_num_edges = 5;

  for (const bool use_imu : {true, false}) {
    for (const bool refine : {true, false}) {
      options.use_imu = use_imu;
      options.skip_bundle_adjustment = !refine;
      options.skip_retriangulation = !refine;
      auto reconstruction = std::make_shared<Reconstruction>();
      GlobalMapper global_mapper(database_cache);
      global_mapper.BeginReconstruction(reconstruction);
      ASSERT_TRUE(global_mapper.Solve(options));
      ASSERT_EQ(reconstruction->NumRegFrames(), scene.frame_ids.size());
      // Bundle adjustment and retriangulation without the IMU drop the
      // metric scale.
      EXPECT_EQ(reconstruction->HasMetricScale(), use_imu && !refine);
      EXPECT_EQ(global_mapper.ImuEdges().empty(), !use_imu);
      EXPECT_EQ(global_mapper.ImuStates().empty(), !use_imu || refine);
      if (!use_imu || refine) {
        continue;
      }

      ASSERT_EQ(global_mapper.ImuEdges().size(), 1);
      EXPECT_EQ(global_mapper.ImuEdges()[0].edges.size(),
                scene.frame_ids.size() - 1);
      EXPECT_EQ(global_mapper.ImuStates().size(), scene.frame_ids.size());
      const GlobalPositioningImuSummary& summary =
          global_mapper.ImuGlobalPositioningSummary();
      EXPECT_EQ(summary.num_used_edges, scene.frame_ids.size() - 1);

      // Metric scale over 2 s baselines.
      double gt_length = 0;
      double length = 0;
      for (size_t i = 0; i + 10 < scene.frame_ids.size(); ++i) {
        const auto center = [&](const Reconstruction& r, size_t k) {
          return r.Frame(scene.frame_ids[k]).RigFromWorld().TgtOriginInSrc();
        };
        gt_length += (center(scene.gt, i + 10) - center(scene.gt, i)).norm();
        length += (center(*reconstruction, i + 10) - center(*reconstruction, i))
                      .norm();
      }
      EXPECT_NEAR(length / gt_length, 1.0, 0.01);

      // Gravity along -Z of the ground truth world.
      const frame_t frame_id = scene.frame_ids[0];
      const Eigen::Quaterniond gt_from_world =
          scene.gt.Frame(frame_id).RigFromWorld().rotation().inverse() *
          reconstruction->Frame(frame_id).RigFromWorld().rotation();
      EXPECT_LT(RadToDeg(std::acos(
                    std::clamp((gt_from_world * summary.gravity_direction)
                                   .dot(-Eigen::Vector3d::UnitZ()),
                               -1.0,
                               1.0))),
                1.0);
    }
  }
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

}  // namespace
}  // namespace colmap
