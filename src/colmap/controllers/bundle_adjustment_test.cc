// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/bundle_adjustment.h"

#include "colmap/controllers/option_manager.h"
#include "colmap/estimators/bundle_adjustment.h"
#include "colmap/scene/database.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/testing.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(BundleAdjustmentController, EmptyReconstruction) {
  auto reconstruction = std::make_shared<Reconstruction>();

  OptionManager options;
  BundleAdjustmentController controller(options, reconstruction);
  EXPECT_NO_THROW(controller.Run());

  EXPECT_EQ(reconstruction->NumRegImages(), 0);
  EXPECT_EQ(reconstruction->NumPoints3D(), 0);
}

TEST(BundleAdjustmentController, StopsBeforeOptimization) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 50;
  SynthesizeDataset(synthetic_options, &gt_reconstruction);

  auto reconstruction = std::make_shared<Reconstruction>(gt_reconstruction);
  OptionManager options;
  BundleAdjustmentController controller(options, reconstruction);
  bool stop_checked = false;
  controller.SetCheckIfStoppedFunc([&stop_checked]() {
    stop_checked = true;
    return true;
  });
  controller.Run();

  EXPECT_TRUE(stop_checked);
  EXPECT_THAT(*reconstruction, ReconstructionEq(gt_reconstruction));
}

TEST(BundleAdjustmentController, Reconstruction) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 2;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 100;
  SynthesizeDataset(synthetic_options, &gt_reconstruction);

  SyntheticNoiseOptions noise_options;
  noise_options.point2D_stddev = 0.1;
  noise_options.point3D_stddev = 0.1;
  noise_options.rig_from_world_rotation_stddev = 0.1;
  noise_options.rig_from_world_translation_stddev = 0.1;

  const auto database_path = CreateTestDir() / "database.db";
  Database::Open(database_path);

  // Without usable priors, position priors fall back to standard BA.
  for (const bool use_prior_position : {false, true}) {
    auto reconstruction = std::make_shared<Reconstruction>(gt_reconstruction);
    SynthesizeNoise(noise_options, reconstruction.get());

    OptionManager options;
    *options.database_path = database_path;
    options.bundle_adjustment->pose_prior.use_position = use_prior_position;
    BundleAdjustmentController controller(options, reconstruction);
    controller.Run();

    EXPECT_THAT(gt_reconstruction,
                ReconstructionNear(*reconstruction,
                                   /*max_rotation_error_deg=*/0.1,
                                   /*max_proj_center_error=*/0.1,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

TEST(BundleAdjustmentController, AlignsToPositionPriorsFromDatabase) {
  const auto database_path = CreateTestDir() / "database.db";
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 5;
  synthetic_options.num_points3D = 50;
  synthetic_options.prior_position = true;
  SynthesizeDataset(synthetic_options,
                    &gt_reconstruction,
                    Database::Open(database_path).get());

  // Start in a frame far from the priors so that the alignment is detectable.
  auto reconstruction = std::make_shared<Reconstruction>(gt_reconstruction);
  reconstruction->Transform(Sim3d(
      2.5,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(10.0, -5.0, 2.0)));

  OptionManager options;
  *options.database_path = database_path;
  options.bundle_adjustment->pose_prior.use_position = true;
  options.bundle_adjustment->pose_prior.position_alignment_ransac.random_seed =
      0;
  BundleAdjustmentController controller(options, reconstruction);
  controller.Run();

  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(*reconstruction,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-3,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0,
                                 /*align=*/false));
}

TEST(BundleAdjustmentController, MissingDatabasePathThrowsWhenPriorsEnabled) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 3;
  synthetic_options.num_points3D = 30;
  SynthesizeDataset(synthetic_options, &gt_reconstruction);

  auto reconstruction = std::make_shared<Reconstruction>(gt_reconstruction);
  OptionManager options;
  options.bundle_adjustment->pose_prior.use_position = true;

  BundleAdjustmentController empty_db_controller(options, reconstruction);
  EXPECT_THAT([&]() { empty_db_controller.Run(); },
              testing::ThrowsMessage<std::invalid_argument>(
                  testing::HasSubstr("database_path must be specified")));

  const auto missing_db_path = CreateTestDir() / "missing.db";
  *options.database_path = missing_db_path;
  BundleAdjustmentController missing_db_controller(options, reconstruction);
  EXPECT_THAT([&]() { missing_db_controller.Run(); },
              testing::ThrowsMessage<std::invalid_argument>(
                  testing::HasSubstr("does not exist")));
  EXPECT_FALSE(std::filesystem::exists(missing_db_path));
}

TEST(BundleAdjustmentController, CameraPriorsFromDatabase) {
  const auto database_path = CreateTestDir() / "database.db";
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 4;
  synthetic_options.num_points3D = 40;
  synthetic_options.camera_model_id = SimpleRadialCameraModel::model_id;
  synthetic_options.camera_width = 1600;
  synthetic_options.camera_height = 1200;
  synthetic_options.camera_params = {1000.0, 800.0, 600.0, 0.0};
  synthetic_options.camera_has_prior_focal_length = true;
  SynthesizeDataset(synthetic_options,
                    &gt_reconstruction,
                    Database::Open(database_path).get());

  // Missing database_path throws when focal prior is active with
  // refine_focal_length=true, but succeeds when refine_focal_length=false.
  {
    auto reconstruction = std::make_shared<Reconstruction>(gt_reconstruction);
    OptionManager options;
    options.bundle_adjustment->print_summary = false;
    options.bundle_adjustment->camera_prior.focal_length_stddev = 1e-3;
    BundleAdjustmentController empty_db_controller(options, reconstruction);
    EXPECT_THAT([&]() { empty_db_controller.Run(); },
                testing::ThrowsMessage<std::invalid_argument>(
                    testing::HasSubstr("database_path must be specified")));

    options.bundle_adjustment->refine_focal_length = false;
    BundleAdjustmentController no_focal_refine_controller(options,
                                                          reconstruction);
    EXPECT_NO_THROW(no_focal_refine_controller.Run());
  }

  // With database_path set, a tight focal prior pulls the camera focal length
  // away from the noiseless synthetic ground truth (1000) toward the database
  // prior (1150).
  {
    auto database = Database::Open(database_path);
    Camera db_camera = database->ReadCamera(1);
    db_camera.params[0] = 1150.0;
    database->UpdateCamera(db_camera);
    database->Close();

    auto reconstruction = std::make_shared<Reconstruction>(gt_reconstruction);
    OptionManager options;
    *options.database_path = database_path;
    options.bundle_adjustment->print_summary = false;
    options.bundle_adjustment->camera_prior.focal_length_stddev = 1e-4;
    BundleAdjustmentController controller(options, reconstruction);
    controller.Run();
    EXPECT_NEAR(reconstruction->Camera(1).params[0], 1150.0, 2.0);
  }
}

}  // namespace
}  // namespace colmap
