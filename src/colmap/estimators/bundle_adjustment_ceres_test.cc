// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_ceres.h"

#include "colmap/estimators/cost_functions/manifold.h"
#include "colmap/geometry/gps.h"
#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/geometry/sim3_matchers.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/models.h"
#include "colmap/util/cuda.h"

#include <limits>
#include <utility>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

// Due to pose normalization operations, constant variables may not be perfectly
// fixed during bundle adjustment.
constexpr double kConstantPoseVarEps = 1e-9;

#define CheckVariableCamera(camera, orig_camera)       \
  {                                                    \
    const size_t focal_length_idx =                    \
        SimpleRadialCameraModel::focal_length_idxs[0]; \
    const size_t extra_param_idx =                     \
        SimpleRadialCameraModel::extra_params_idxs[0]; \
    EXPECT_NE((camera).params[focal_length_idx],       \
              (orig_camera).params[focal_length_idx]); \
    EXPECT_NE((camera).params[extra_param_idx],        \
              (orig_camera).params[extra_param_idx]);  \
  }

#define CheckConstantCamera(camera, orig_camera)       \
  {                                                    \
    const size_t focal_length_idx =                    \
        SimpleRadialCameraModel::focal_length_idxs[0]; \
    const size_t extra_param_idx =                     \
        SimpleRadialCameraModel::extra_params_idxs[0]; \
    EXPECT_EQ((camera).params[focal_length_idx],       \
              (orig_camera).params[focal_length_idx]); \
    EXPECT_EQ((camera).params[extra_param_idx],        \
              (orig_camera).params[extra_param_idx]);  \
  }

#define CheckVariableCamFromWorld(image, orig_image)                   \
  {                                                                    \
    EXPECT_THAT((image).CamFromWorld(),                                \
                testing::Not(Rigid3dEq((orig_image).CamFromWorld()))); \
  }

#define CheckConstantCamFromWorld(image, orig_image)     \
  {                                                      \
    EXPECT_THAT((image).CamFromWorld(),                  \
                Rigid3dNear((orig_image).CamFromWorld(), \
                            kConstantPoseVarEps,         \
                            kConstantPoseVarEps));       \
  }

#define CheckVariablePoint(point, orig_point) \
  {                                           \
    EXPECT_NE((point).xyz, (orig_point).xyz); \
  }

#define CheckConstantPoint(point, orig_point) \
  {                                           \
    EXPECT_EQ((point).xyz, (orig_point).xyz); \
  }

namespace colmap {
namespace {

// Helper to get Problem from BundleAdjuster (requires casting to Ceres impl)
inline ceres::Problem& GetCeresProblem(BundleAdjuster& bundle_adjuster) {
  auto* ceres_ba = dynamic_cast<CeresBundleAdjuster*>(&bundle_adjuster);
  CHECK_NOTNULL(ceres_ba);
  return *ceres_ba->Problem();
}

// Helper to get ceres::Solver::Summary from base summary
inline const ceres::Solver::Summary& GetCeresSummary(
    const BundleAdjustmentSummary* summary) {
  auto* ceres_summary =
      dynamic_cast<const CeresBundleAdjustmentSummary*>(summary);
  CHECK_NOTNULL(ceres_summary);
  return ceres_summary->ceres_summary;
}

struct PosePriorScene {
  Reconstruction gt_reconstruction;
  BundleAdjustmentPriors priors;
  BundleAdjustmentConfig config;
};

// Synthesizes a single-rig scene with position priors and a config containing
// all registered images.
PosePriorScene SynthesizePosePriorScene(int num_cameras_per_rig,
                                        int num_frames_per_rig,
                                        int num_points3D) {
  PosePriorScene scene;
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = num_cameras_per_rig;
  options.num_frames_per_rig = num_frames_per_rig;
  options.num_points3D = num_points3D;
  options.prior_position = true;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  SynthesizeDataset(options, &scene.gt_reconstruction, database.get());
  scene.priors.pose_priors = database->ReadAllPosePriors();
  for (const image_t image_id : scene.gt_reconstruction.RegImageIds()) {
    scene.config.AddImage(image_id);
  }
  return scene;
}

#ifdef COLMAP_CUDA_ENABLED
TEST(CeresBundleAdjustmentOptions, FallsBackToCpuWithoutCudaDevice) {
  if (GetNumCudaDevices() > 0) {
    GTEST_SKIP() << "CUDA GPU is available";
  }

  CeresBundleAdjustmentOptions options;
  options.use_gpu = true;
  options.min_num_images_gpu_solver = 0;

  const ceres::Solver::Options solver_options =
      options.CreateSolverOptions(BundleAdjustmentConfig(), ceres::Problem());
  EXPECT_EQ(solver_options.dense_linear_algebra_library_type,
            options.solver_options.dense_linear_algebra_library_type);
  EXPECT_EQ(solver_options.sparse_linear_algebra_library_type,
            options.solver_options.sparse_linear_algebra_library_type);
}
#endif  // COLMAP_CUDA_ENABLED

TEST(DefaultBundleAdjuster, NominalMultiCameraRig) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);

  Reconstruction reconstruction = gt_reconstruction;

  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  BundleAdjustmentOptions options;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
}

TEST(DefaultBundleAdjuster, Cancellation) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 20;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  int num_checks = 0;
  BundleAdjustmentOptions options;
  options.check_if_stopped = [&num_checks]() {
    ++num_checks;
    return true;
  };
  const auto summary =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction)
          ->Solve();

  EXPECT_EQ(num_checks, 1);
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::USER_SUCCESS);
}

TEST(DefaultBundleAdjuster, ThreeViewSpherical) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.camera_model_id =
      EquirectangularCameraModel::model_id;
  synthetic_dataset_options.camera_width = 1000;
  synthetic_dataset_options.camera_height = 500;
  synthetic_dataset_options.camera_params = {1000, 500};
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  ASSERT_TRUE(reconstruction.Camera(1).IsSpherical());
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.AddImage(3);

  BundleAdjustmentOptions options;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // The spherical model has no focal length; its (w, h) parameters are held
  // constant during bundle adjustment.
  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    EXPECT_EQ(camera.params, orig_reconstruction.Camera(camera_id).params);
  }

  CheckVariableCamFromWorld(reconstruction.Image(1),
                            orig_reconstruction.Image(1));
  CheckVariableCamFromWorld(reconstruction.Image(2),
                            orig_reconstruction.Image(2));
  CheckVariableCamFromWorld(reconstruction.Image(3),
                            orig_reconstruction.Image(3));
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(DefaultBundleAdjuster, TwoViewRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  BundleAdjustmentOptions options;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // 100 points, 4 images, 2 residuals per point per image
  EXPECT_EQ(GetCeresSummary(summary.get()).num_residuals_reduced, 800);
  // 100 x 3 point parameters
  // + 2 x 6 rig_from_world parameters
  // + 1 x 6 sensor_from_rig parameters
  // + 2 x 2 camera parameters
  EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
            322);

  CheckVariableCamera(reconstruction.Camera(1), orig_reconstruction.Camera(1));
  CheckVariableCamFromWorld(reconstruction.Image(1),
                            orig_reconstruction.Image(1));

  CheckVariableCamera(reconstruction.Camera(2), orig_reconstruction.Camera(2));
  CheckVariableCamFromWorld(reconstruction.Image(2),
                            orig_reconstruction.Image(2));

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(DefaultBundleAdjuster, ManyViewRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  BundleAdjustmentOptions options;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // 100 points, 30 images, 2 residuals per point per image
  EXPECT_EQ(GetCeresSummary(summary.get()).num_residuals_reduced, 6000);
  // 100 x 3 point parameters
  // + 10 x 6 rig_from_world parameters
  // + 4 x 6 sensor_from_rig parameters
  // + 6 x 2 camera parameters
  EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
            396);

  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    CheckVariableCamera(camera, orig_reconstruction.Camera(camera_id));
  }

  for (const image_t image_id : reconstruction.RegImageIds()) {
    CheckVariableCamFromWorld(reconstruction.Image(image_id),
                              orig_reconstruction.Image(image_id));
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(DefaultBundleAdjuster, ManyViewRigConstantSensorFromRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  config.SetConstantSensorFromRigPose(reconstruction.Camera(2).SensorId());

  BundleAdjustmentOptions options;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // 100 points, 30 images, 2 residuals per point per image
  EXPECT_EQ(GetCeresSummary(summary.get()).num_residuals_reduced, 6000);
  // 100 x 3 point parameters
  // + 10 x 6 rig_from_world parameters
  // + 3 x 6 sensor_from_rig parameters
  // + 6 x 2 camera parameters
  EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
            390);

  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    CheckVariableCamera(camera, orig_reconstruction.Camera(camera_id));
  }

  for (const image_t image_id : reconstruction.RegImageIds()) {
    CheckVariableCamFromWorld(reconstruction.Image(image_id),
                              orig_reconstruction.Image(image_id));
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(DefaultBundleAdjuster, ManyViewRigConstantRigFromWorld) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  const frame_t constant_frame_id = 1;
  config.SetConstantRigFromWorldPose(constant_frame_id);

  BundleAdjustmentOptions options;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // 100 points, 30 images, 2 residuals per point per image
  EXPECT_EQ(GetCeresSummary(summary.get()).num_residuals_reduced, 6000);
  // 100 x 3 point parameters
  // + 9 x 6 rig_from_world parameters
  // + 4 x 6 sensor_from_rig parameters
  // + 6 x 2 camera parameters
  EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
            390);

  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    CheckVariableCamera(camera, orig_reconstruction.Camera(camera_id));
  }

  for (const image_t image_id : reconstruction.RegImageIds()) {
    const auto& image = reconstruction.Image(image_id);
    if (image.FrameId() == constant_frame_id &&
        image.FramePtr()->RigPtr()->IsRefSensor(
            image.CameraPtr()->SensorId())) {
      CheckConstantCamFromWorld(image, orig_reconstruction.Image(image_id));
    } else {
      CheckVariableCamFromWorld(image, orig_reconstruction.Image(image_id));
    }
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(DefaultBundleAdjuster, NoReferenceSensorConstantSensorFromRig) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Delete observations from the two reference images.
  THROW_CHECK(reconstruction.Image(1).IsRefInFrame());
  THROW_CHECK(reconstruction.Image(3).IsRefInFrame());
  for (const image_t ref_image_id : {1, 3}) {
    for (point2D_t i = 0; i < reconstruction.Image(ref_image_id).NumPoints2D();
         ++i) {
      if (reconstruction.Image(ref_image_id).Point2D(i).HasPoint3D()) {
        reconstruction.DeleteObservation(ref_image_id, i);
      }
    }
  }

  // Only add two non-reference images.
  BundleAdjustmentOptions options;
  BundleAdjustmentConfig config;
  config.AddImage(2);
  config.AddImage(4);

  auto ExpectValidSolve = [&options, &config, &reconstruction](
                              const int num_effective_parameters_reduced) {
    const auto summary =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction)
            ->Solve();
    ASSERT_NE(summary->termination_type,
              BundleAdjustmentTerminationType::FAILURE);
    EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
              num_effective_parameters_reduced);
  };

  // Without reference sensors, sensor_from_rig is held constant even when
  // refine_sensor_from_rig is true: 100 x 3 points + 2 x 6 rig_from_world +
  // 2 x 2 camera params = 316.
  options.refine_rig_from_world = true;
  options.refine_sensor_from_rig = true;
  ExpectValidSolve(316);

  options.refine_rig_from_world = false;
  ExpectValidSolve(304);

  options.refine_rig_from_world = true;
  options.refine_sensor_from_rig = false;
  ExpectValidSolve(316);

  config.SetConstantRigFromWorldPose(1);
  ExpectValidSolve(310);

  config.SetConstantRigFromWorldPose(2);
  ExpectValidSolve(304);
}

TEST(DefaultBundleAdjuster, ConstantRigFromWorldRotation) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.AddImage(3);

  BundleAdjustmentOptions options;
  options.constant_rig_from_world_rotation = true;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // 100 points, 3 images, 2 residuals per point per image
  EXPECT_EQ(GetCeresSummary(summary.get()).num_residuals_reduced, 600);
  // 100 x 3 point parameters
  // + 3 x 3 translation parameters
  // + 3 x 2 camera parameters
  EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
            315);

  // Check rotations are constant and translations are variable for all images.
  for (const image_t image_id : reconstruction.RegImageIds()) {
    const auto& image = reconstruction.Image(image_id);
    const auto& orig_image = orig_reconstruction.Image(image_id);
    EXPECT_LE(image.CamFromWorld().rotation().angularDistance(
                  orig_image.CamFromWorld().rotation()),
              kConstantPoseVarEps);
    EXPECT_GT((image.CamFromWorld().translation() -
               orig_image.CamFromWorld().translation())
                  .norm(),
              kConstantPoseVarEps);
  }

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(DefaultBundleAdjuster, PartiallyContainedTracksForceToOptimizePoint) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  synthetic_dataset_options.num_points2D_without_point3D = 0;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  const point3D_t variable_point3D_id =
      reconstruction.Image(3).Point2D(0).point3D_id;
  const point3D_t add_variable_point3D_id =
      reconstruction.Image(3).Point2D(1).point3D_id;
  const point3D_t add_constant_point3D_id =
      reconstruction.Image(3).Point2D(2).point3D_id;
  reconstruction.DeleteObservation(3, 0);

  const auto orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.SetConstantRigFromWorldPose(1);
  config.SetConstantRigFromWorldPose(2);
  config.AddVariablePoint(add_variable_point3D_id);
  config.AddConstantPoint(add_constant_point3D_id);

  BundleAdjustmentOptions options;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // 100 points, 2 images, 2 residuals per point per image
  // + 2 residuals in 3rd image for added variable 3D point
  // (added constant point does not add residuals since the image/camera
  // is also constant).
  EXPECT_EQ(GetCeresSummary(summary.get()).num_residuals_reduced, 402);
  // 2 x 3 point parameters
  // 2 x 2 camera parameters
  EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
            10);

  CheckVariableCamera(reconstruction.Camera(1), orig_reconstruction.Camera(1));
  CheckConstantCamFromWorld(reconstruction.Image(1),
                            orig_reconstruction.Image(1));

  CheckVariableCamera(reconstruction.Camera(2), orig_reconstruction.Camera(2));
  CheckConstantCamFromWorld(reconstruction.Image(2),
                            orig_reconstruction.Image(2));

  CheckConstantCamera(reconstruction.Camera(3), orig_reconstruction.Camera(3));
  CheckConstantCamFromWorld(reconstruction.Image(3),
                            orig_reconstruction.Image(3));

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    if (point3D_id == variable_point3D_id ||
        point3D_id == add_variable_point3D_id) {
      CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
    } else {
      CheckConstantPoint(point3D, orig_reconstruction.Point3D(point3D_id));
    }
  }
}

TEST(DefaultBundleAdjuster, ConstantFocalLength) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const auto orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  options.refine_focal_length = false;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // 100 points, 2 images, 2 residuals per point per image
  EXPECT_EQ(GetCeresSummary(summary.get()).num_residuals_reduced, 400);
  // 100 x 3 point parameters
  // + 2 x 6 rig_from_world parameters
  // + 2 camera parameters
  EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
            314);

  CheckVariableCamFromWorld(reconstruction.Image(1),
                            orig_reconstruction.Image(1));
  CheckVariableCamFromWorld(reconstruction.Image(2),
                            orig_reconstruction.Image(2));

  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];

  const auto& camera0 = reconstruction.Camera(1);
  const auto& orig_camera0 = orig_reconstruction.Camera(1);
  EXPECT_TRUE(camera0.params[focal_length_idx] ==
              orig_camera0.params[focal_length_idx]);
  EXPECT_TRUE(camera0.params[extra_param_idx] !=
              orig_camera0.params[extra_param_idx]);

  const auto& camera1 = reconstruction.Camera(2);
  const auto& orig_camera1 = orig_reconstruction.Camera(2);
  EXPECT_TRUE(camera1.params[focal_length_idx] ==
              orig_camera1.params[focal_length_idx]);
  EXPECT_TRUE(camera1.params[extra_param_idx] !=
              orig_camera1.params[extra_param_idx]);

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(DefaultBundleAdjuster, ConstantExtraParam) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const auto orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  options.refine_extra_params = false;
  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  const auto summary = bundle_adjuster->Solve();
  ASSERT_NE(summary->termination_type,
            BundleAdjustmentTerminationType::FAILURE);

  EXPECT_EQ(config.NumResiduals(reconstruction),
            GetCeresProblem(*bundle_adjuster).NumResiduals());

  // 100 points, 2 images, 2 residuals per point per image
  EXPECT_EQ(GetCeresSummary(summary.get()).num_residuals_reduced, 400);
  // 100 x 3 point parameters
  // + 2 x 6 rig_from_world parameters
  // + 2 camera parameters
  EXPECT_EQ(GetCeresSummary(summary.get()).num_effective_parameters_reduced,
            314);

  CheckVariableCamFromWorld(reconstruction.Image(1),
                            orig_reconstruction.Image(1));
  CheckVariableCamFromWorld(reconstruction.Image(2),
                            orig_reconstruction.Image(2));

  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];

  const auto& camera0 = reconstruction.Camera(1);
  const auto& orig_camera0 = orig_reconstruction.Camera(1);
  EXPECT_TRUE(camera0.params[focal_length_idx] !=
              orig_camera0.params[focal_length_idx]);
  EXPECT_TRUE(camera0.params[extra_param_idx] ==
              orig_camera0.params[extra_param_idx]);

  const auto& camera1 = reconstruction.Camera(2);
  const auto& orig_camera1 = orig_reconstruction.Camera(2);
  EXPECT_TRUE(camera1.params[focal_length_idx] !=
              orig_camera1.params[focal_length_idx]);
  EXPECT_TRUE(camera1.params[extra_param_idx] ==
              orig_camera1.params[extra_param_idx]);

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    CheckVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST(DefaultBundleAdjuster, FreeGaugeMatchesConstantPose) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);

  Reconstruction noisy_reconstruction = gt_reconstruction;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &noisy_reconstruction);

  const auto solve = [](bool fix_first_pose, Reconstruction& reconstruction) {
    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }
    if (fix_first_pose) {
      config.SetConstantRigFromWorldPose(1);
    }
    const auto summary = CreateDefaultCeresBundleAdjuster(
                             BundleAdjustmentOptions(), config, reconstruction)
                             ->Solve();
    EXPECT_EQ(summary->termination_type,
              BundleAdjustmentTerminationType::CONVERGENCE);
    return GetCeresSummary(summary.get()).final_cost;
  };

  Reconstruction fixed_reconstruction = noisy_reconstruction;
  const double fixed_cost =
      solve(/*fix_first_pose=*/true, fixed_reconstruction);
  Reconstruction free_reconstruction = noisy_reconstruction;
  const double free_cost = solve(/*fix_first_pose=*/false, free_reconstruction);

  // The gauge does not change the optimum, only its representative.
  EXPECT_NEAR(free_cost, fixed_cost, 1e-6 * fixed_cost);
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(free_reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
}

TEST(DefaultBundleAdjuster, FreeGaugeDampingFloorKeepsStepsValid) {
  SetPRNGSeed(42);
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);

  // Place cameras along a narrow baseline at distance 5 from the point cloud
  // (b / Z ~ 4e-4) and reproject exact 2D observations.
  constexpr double kBaseline = 2e-3;
  for (const frame_t frame_id : gt_reconstruction.RegFrameIds()) {
    const double x = kBaseline * (static_cast<int>(frame_id) - 2);
    const Eigen::Vector3d proj_center(x, 0.0, -5.0);
    gt_reconstruction.Frame(frame_id).SetRigFromWorld(
        Rigid3d(Eigen::Quaterniond::Identity(), -proj_center));
  }
  for (const image_t image_id : gt_reconstruction.RegImageIds()) {
    Image& image = gt_reconstruction.Image(image_id);
    const Camera& camera = *image.CameraPtr();
    for (Point2D& point2D : image.Points2D()) {
      if (point2D.HasPoint3D()) {
        point2D.xy = *camera.ImgFromCam(
            image.CamFromWorld() *
            gt_reconstruction.Point3D(point2D.point3D_id).xyz);
      }
    }
  }

  // Perturb camera orientations with a slight inward vergence bias and keep
  // rotations fixed to exercise an ill-conditioned free-gauge translation and
  // point update.
  Reconstruction noisy_reconstruction = gt_reconstruction;
  for (const frame_t frame_id : noisy_reconstruction.RegFrameIds()) {
    const double x = kBaseline * (static_cast<int>(frame_id) - 2);
    const double yaw = -0.195 * x;
    Rigid3d& rig_from_world =
        noisy_reconstruction.Frame(frame_id).RigFromWorld();
    rig_from_world.rotation() =
        Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Eigen::Vector3d::UnitY())) *
        rig_from_world.rotation();
  }

  BundleAdjustmentConfig config;
  for (const image_t image_id : noisy_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  auto count_invalid_steps = [&](const double max_trust_region_radius) {
    Reconstruction reconstruction = noisy_reconstruction;
    BundleAdjustmentOptions options;
    options.refine_focal_length = false;
    options.refine_extra_params = false;
    options.constant_rig_from_world_rotation = true;
    options.ceres->loss_function_type = CeresLossFunctionType::HUBER;
    options.ceres->solver_options.max_trust_region_radius =
        max_trust_region_radius;
    options.ceres->solver_options.max_num_iterations = 50;
    const auto summary =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction)
            ->Solve();
    EXPECT_TRUE(summary->IsSolutionUsable());
    if (!summary->IsSolutionUsable()) {
      return -1;
    }
    const auto& ceres_summary = GetCeresSummary(summary.get());

    int num_invalid_steps = 0;
    for (const auto& iteration : ceres_summary.iterations) {
      if (!iteration.step_is_valid) {
        ++num_invalid_steps;
      }
    }
    return num_invalid_steps;
  };

  // Without capping max_trust_region_radius (Ceres's 1e16 default), the LM
  // damping 1 / tr_radius vanishes below machine precision, causing repeated
  // Cholesky factorization failures on the rank-deficient free-gauge system.
  EXPECT_GT(count_invalid_steps(1e16), 0);

  // With the default 1e8 cap (damping floor 1e-8), all steps remain valid.
  EXPECT_EQ(
      count_invalid_steps(BundleAdjustmentOptions()
                              .ceres->solver_options.max_trust_region_radius),
      0);
}

TEST(DefaultBundleAdjuster, PosePriorAlignmentRobustToOutliers) {
  PosePriorScene scene = SynthesizePosePriorScene(
      /*num_cameras_per_rig=*/1, /*num_frames_per_rig=*/7, /*num_points3D=*/50);

  Reconstruction reconstruction = scene.gt_reconstruction;

  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point3D_stddev = 0.2;
  synthetic_noise_options.rig_from_world_rotation_stddev = 1.0;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.2;
  synthetic_noise_options.prior_position_stddev = 0.05;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  std::vector<PosePrior>& pose_priors = scene.priors.pose_priors;
  // Add 2 outlier priors with very large covariance
  pose_priors.at(0).position += Eigen::Vector3d::Constant(10);
  pose_priors.at(0).position_covariance = Eigen::Matrix3d::Identity() * 1e6;
  pose_priors.at(1).position += Eigen::Vector3d::Constant(1);
  pose_priors.at(1).position_covariance = Eigen::Matrix3d::Identity() * 1e2;

  BundleAdjustmentOptions ba_options;
  ba_options.pose_prior.use_position = true;
  ba_options.pose_prior.position_alignment_ransac.random_seed = 0;
  ba_options.pose_prior.position_alignment_ransac.max_error = 0.0;

  auto adjuster = CreateDefaultBundleAdjuster(
      ba_options, scene.config, reconstruction, scene.priors);
  auto summary = adjuster->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_TRUE(reconstruction.HasMetricScale());

  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02));
}

TEST(DefaultBundleAdjuster, PosePriorDisabledOrInsufficientPriorsIgnored) {
  PosePriorScene scene = SynthesizePosePriorScene(
      /*num_cameras_per_rig=*/1, /*num_frames_per_rig=*/5, /*num_points3D=*/50);

  Reconstruction noisy_reconstruction = scene.gt_reconstruction;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.5;
  synthetic_noise_options.point3D_stddev = 0.1;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.1;
  SynthesizeNoise(synthetic_noise_options, &noisy_reconstruction);

  Reconstruction plain_reconstruction = noisy_reconstruction;
  auto plain_adjuster = CreateDefaultCeresBundleAdjuster(
      BundleAdjustmentOptions(), scene.config, plain_reconstruction);
  const int expected_num_residuals =
      plain_adjuster->Problem()->NumResidualBlocks();
  ASSERT_TRUE(plain_adjuster->Solve()->IsSolutionUsable());

  // Case 1: fewer than 3 priors (< 3 required for Sim3 alignment).
  BundleAdjustmentPriors two_priors = scene.priors;
  two_priors.pose_priors.resize(2);

  // Case 2: >= 3 priors whose Sim3 alignment fails (coincident prior
  // positions).
  BundleAdjustmentPriors unalignable_priors = scene.priors;
  for (PosePrior& prior : unalignable_priors.pose_priors) {
    prior.position = Eigen::Vector3d::Zero();
  }

  BundleAdjustmentOptions enabled_options;
  enabled_options.pose_prior.use_position = true;

  // Case 3: usable priors that are not enabled in the options.
  const std::vector<std::pair<BundleAdjustmentOptions, BundleAdjustmentPriors>>
      cases = {{enabled_options, two_priors},
               {enabled_options, unalignable_priors},
               {BundleAdjustmentOptions(), scene.priors}};
  for (const auto& [ba_options, priors] : cases) {
    Reconstruction reconstruction = noisy_reconstruction;
    auto adjuster = CreateDefaultCeresBundleAdjuster(
        ba_options, scene.config, reconstruction, priors);

    EXPECT_FALSE(adjuster->NormalizedFromMetric().has_value());
    EXPECT_FALSE(reconstruction.HasMetricScale());
    EXPECT_EQ(adjuster->Problem()->NumResidualBlocks(), expected_num_residuals);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_THAT(plain_reconstruction,
                ReconstructionNear(reconstruction,
                                   /*max_rotation_error_deg=*/1e-5,
                                   /*max_proj_center_error=*/1e-5,
                                   /*max_scale_error=*/1e-5,
                                   /*num_obs_tolerance=*/0.0));
    EXPECT_THAT(scene.gt_reconstruction,
                ReconstructionNear(reconstruction,
                                   /*max_rotation_error_deg=*/0.1,
                                   /*max_proj_center_error=*/0.1,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

TEST(DefaultBundleAdjuster, PosePriorMissingPositionCov) {
  PosePriorScene scene = SynthesizePosePriorScene(/*num_cameras_per_rig=*/1,
                                                  /*num_frames_per_rig=*/7,
                                                  /*num_points3D=*/100);

  Reconstruction reconstruction = scene.gt_reconstruction;

  std::vector<PosePrior>& pose_priors = scene.priors.pose_priors;
  for (PosePrior& pose_prior : pose_priors) {
    EXPECT_FALSE(pose_prior.HasPositionCov());
  }

  BundleAdjustmentOptions ba_options;
  ba_options.pose_prior.use_position = true;
  ba_options.pose_prior.position_alignment_ransac.random_seed = 0;
  ba_options.ceres->prior_position_loss_function_type =
      CeresLossFunctionType::CAUCHY;

  auto adjuster = CreateDefaultBundleAdjuster(
      ba_options, scene.config, reconstruction, scene.priors);
  auto summary = adjuster->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());

  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02));
}

TEST(DefaultBundleAdjuster,
     PosePriorConstantSensorFromRigWithMissingPositionCov) {
  PosePriorScene scene = SynthesizePosePriorScene(
      /*num_cameras_per_rig=*/2, /*num_frames_per_rig=*/3, /*num_points3D=*/50);
  Reconstruction& reconstruction = scene.gt_reconstruction;

  std::vector<PosePrior>& pose_priors = scene.priors.pose_priors;
  for (const PosePrior& pose_prior : pose_priors) {
    EXPECT_FALSE(pose_prior.HasPositionCov());
  }

  BundleAdjustmentOptions ba_options;
  ba_options.pose_prior.use_position = true;
  ba_options.refine_sensor_from_rig = false;
  auto adjuster = CreateDefaultBundleAdjuster(
      ba_options, scene.config, reconstruction, scene.priors);
  ceres::Problem& problem = GetCeresProblem(*adjuster);

  for (auto& [_, rig] : reconstruction.Rigs()) {
    for (auto& [_, sensor_from_rig] : rig.NonRefSensors()) {
      ASSERT_TRUE(sensor_from_rig.has_value());
      ASSERT_TRUE(problem.HasParameterBlock(sensor_from_rig->params.data()));
      EXPECT_TRUE(
          problem.IsParameterBlockConstant(sensor_from_rig->params.data()));
    }
  }
}

TEST(DefaultBundleAdjuster, PosePriorOptimizationRobustToOutliers) {
  PosePriorScene scene = SynthesizePosePriorScene(/*num_cameras_per_rig=*/1,
                                                  /*num_frames_per_rig=*/7,
                                                  /*num_points3D=*/100);

  Reconstruction reconstruction = scene.gt_reconstruction;

  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point3D_stddev = 0.2;
  synthetic_noise_options.rig_from_world_rotation_stddev = 1.0;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.2;
  synthetic_noise_options.prior_position_stddev = 0.05;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);

  std::vector<PosePrior>& pose_priors = scene.priors.pose_priors;
  // Add 2 confident but wrong priors.
  pose_priors[0].position_covariance = Eigen::Matrix3d::Identity() * 0.01;
  pose_priors[0].position += Eigen::Vector3d::Constant(10);
  pose_priors[1].position_covariance = Eigen::Matrix3d::Identity() * 1.01;
  pose_priors[1].position += Eigen::Vector3d::Constant(10);

  BundleAdjustmentOptions ba_options;
  ba_options.pose_prior.use_position = true;
  ba_options.pose_prior.position_alignment_ransac.random_seed = 0;
  ba_options.ceres->prior_position_loss_function_type =
      CeresLossFunctionType::CAUCHY;

  auto adjuster = CreateDefaultBundleAdjuster(
      ba_options, scene.config, reconstruction, scene.priors);
  auto summary = adjuster->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());

  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02));
}

TEST(CeresBundleAdjustmentOptions, CheckPriorPositionGemanMcClure) {
  CeresBundleAdjustmentOptions options;
  options.prior_position_loss_function_type =
      CeresLossFunctionType::GEMAN_MCCLURE;
  options.prior_position_loss_scale = 1.0;
  EXPECT_TRUE(options.Check());
  for (const double bad_scale :
       {0.0, 1e-200, 1e200, std::numeric_limits<double>::infinity()}) {
    options.prior_position_loss_scale = bad_scale;
    EXPECT_FALSE(options.Check());
  }
}

TEST(DefaultBundleAdjuster, PosePriorConstantPosesSkipAlignment) {
  PosePriorScene scene = SynthesizePosePriorScene(
      /*num_cameras_per_rig=*/2, /*num_frames_per_rig=*/4, /*num_points3D=*/50);

  // Start in a frame far from the priors so an unwanted Sim3d alignment is
  // clearly detectable.
  Reconstruction shifted_reconstruction = scene.gt_reconstruction;
  shifted_reconstruction.Transform(Sim3d(
      2.5,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(10.0, -5.0, 2.0)));

  struct TestCase {
    const char* name;
    bool refine_rig_from_world;
    bool constant_rig_from_world_rotation;
    bool all_frames_constant;
  };
  const TestCase kCases[] = {
      {"refine_rig_from_world=false", false, false, false},
      {"constant_rig_from_world_rotation=true", true, true, false},
      {"all_frames_constant", true, false, true},
  };

  for (const TestCase& tc : kCases) {
    SCOPED_TRACE(tc.name);
    Reconstruction reconstruction = shifted_reconstruction;
    BundleAdjustmentOptions ba_options;
    ba_options.refine_rig_from_world = tc.refine_rig_from_world;
    ba_options.constant_rig_from_world_rotation =
        tc.constant_rig_from_world_rotation;
    ba_options.refine_sensor_from_rig = true;
    ba_options.pose_prior.use_position = true;
    ba_options.pose_prior.position_alignment_ransac.random_seed = 0;
    BundleAdjustmentConfig ba_config = scene.config;
    if (tc.all_frames_constant) {
      for (const frame_t frame_id : reconstruction.RegFrameIds()) {
        ba_config.SetConstantRigFromWorldPose(frame_id);
      }
    }

    auto adjuster = CreateDefaultBundleAdjuster(
        ba_options, ba_config, reconstruction, scene.priors);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());

    for (const frame_t frame_id : reconstruction.RegFrameIds()) {
      const Rigid3d& orig_pose =
          shifted_reconstruction.Frame(frame_id).RigFromWorld();
      const Rigid3d& solved_pose =
          reconstruction.Frame(frame_id).RigFromWorld();
      if (tc.constant_rig_from_world_rotation) {
        EXPECT_NEAR(
            solved_pose.rotation().angularDistance(orig_pose.rotation()),
            0.0,
            kConstantPoseVarEps);
      } else {
        EXPECT_THAT(
            solved_pose,
            Rigid3dNear(orig_pose, kConstantPoseVarEps, kConstantPoseVarEps));
      }
    }
  }
}

TEST(DefaultBundleAdjuster, PosePriorOnRigCameraWithoutVisualObservations) {
  PosePriorScene scene = SynthesizePosePriorScene(/*num_cameras_per_rig=*/2,
                                                  /*num_frames_per_rig=*/5,
                                                  /*num_points3D=*/60);

  // Strip all 3D point observations from the non-reference camera while
  // keeping position priors only on that camera, verifying that priors on a
  // camera with zero visual tracks are still retained and parameterized.
  FlatHashSet<image_t> non_ref_image_ids;
  for (const image_t image_id : scene.gt_reconstruction.RegImageIds()) {
    Image& image = scene.gt_reconstruction.Image(image_id);
    if (!image.IsRefInFrame()) {
      non_ref_image_ids.insert(image_id);
      for (point2D_t j = 0; j < image.NumPoints2D(); ++j) {
        if (image.Point2D(j).HasPoint3D()) {
          scene.gt_reconstruction.DeleteObservation(image_id, j);
        }
      }
    }
  }
  ASSERT_EQ(non_ref_image_ids.size(), 5);
  Reconstruction reconstruction = scene.gt_reconstruction;
  SyntheticNoiseOptions noise_options;
  noise_options.point3D_stddev = 0.01;
  noise_options.rig_from_world_rotation_stddev = 0.1;
  noise_options.rig_from_world_translation_stddev = 0.005;
  SynthesizeNoise(noise_options, &reconstruction);

  BundleAdjustmentPriors priors;
  for (PosePrior& prior : scene.priors.pose_priors) {
    if (non_ref_image_ids.contains(prior.corr_data_id.id)) {
      prior.position_covariance = 1e-4 * Eigen::Matrix3d::Identity();
      priors.pose_priors.push_back(prior);
    }
  }
  ASSERT_EQ(priors.pose_priors.size(), 5);

  reconstruction.Transform(Sim3d(
      2.5,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.3, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(10.0, -5.0, 2.0)));

  BundleAdjustmentOptions ba_options;
  ba_options.refine_sensor_from_rig = false;
  Reconstruction plain_reconstruction = reconstruction;
  const int plain_num_residuals =
      CreateDefaultCeresBundleAdjuster(
          ba_options, scene.config, plain_reconstruction)
          ->Problem()
          ->NumResidualBlocks();

  ba_options.pose_prior.use_position = true;
  ba_options.pose_prior.position_alignment_ransac.random_seed = 0;

  // The sensor_from_rig is only constrained by the priors but is parameterized:
  // constant if not refined and on the SE(3) manifold otherwise.
  for (const bool refine_sensor_from_rig : {false, true}) {
    BundleAdjustmentOptions options = ba_options;
    options.refine_sensor_from_rig = refine_sensor_from_rig;
    Reconstruction copy = reconstruction;
    auto copy_adjuster =
        CreateDefaultCeresBundleAdjuster(options, scene.config, copy, priors);
    const ceres::Problem& problem = *copy_adjuster->Problem();
    const double* sensor_from_rig = copy.Rigs()
                                        .begin()
                                        ->second.NonRefSensors()
                                        .begin()
                                        ->second->params.data();
    ASSERT_TRUE(problem.HasParameterBlock(sensor_from_rig));
    EXPECT_EQ(problem.IsParameterBlockConstant(sensor_from_rig),
              !refine_sensor_from_rig);
    if (refine_sensor_from_rig) {
      EXPECT_EQ(ParameterBlockTangentSize(problem, sensor_from_rig), 6);
    }
  }

  auto adjuster = CreateDefaultCeresBundleAdjuster(
      ba_options, scene.config, reconstruction, priors);
  EXPECT_EQ(adjuster->Problem()->NumResidualBlocks(), plain_num_residuals + 5);
  ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.05,
                                 /*max_proj_center_error=*/0.05,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02,
                                 /*align=*/false));
}

TEST(DefaultBundleAdjuster, PosePriorMixedConstantPoses) {
  PosePriorScene scene = SynthesizePosePriorScene(
      /*num_cameras_per_rig=*/2, /*num_frames_per_rig=*/6, /*num_points3D=*/60);

  const std::vector<frame_t> reg_frame_ids =
      scene.gt_reconstruction.RegFrameIds();
  ASSERT_EQ(reg_frame_ids.size(), 6);
  const std::vector<frame_t> constant_frame_ids(reg_frame_ids.begin(),
                                                reg_frame_ids.end() - 1);

  for (PosePrior& prior : scene.priors.pose_priors) {
    prior.position_covariance = 1e-2 * Eigen::Matrix3d::Identity();
  }

  // With a mix of constant and variable frames (e.g. fix_existing_frames),
  // constant frames participate in Sim3d alignment while keeping their relative
  // pose rigid, and prior residuals are added only on the variable frames.
  Reconstruction reconstruction = scene.gt_reconstruction;
  SyntheticNoiseOptions noise_options;
  noise_options.point3D_stddev = 0.05;
  noise_options.rig_from_world_rotation_stddev = 0.3;
  noise_options.rig_from_world_translation_stddev = 0.02;
  SynthesizeNoise(noise_options, &reconstruction);
  BundleAdjustmentConfig mixed_config = scene.config;
  for (const frame_t frame_id : constant_frame_ids) {
    reconstruction.Frame(frame_id).SetRigFromWorld(
        scene.gt_reconstruction.Frame(frame_id).RigFromWorld());
    mixed_config.SetConstantRigFromWorldPose(frame_id);
  }
  reconstruction.Transform(Sim3d(
      2.5,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(10.0, -5.0, 2.0)));

  BundleAdjustmentOptions ba_options;
  ba_options.refine_sensor_from_rig = false;
  Reconstruction plain_reconstruction = reconstruction;
  const int plain_num_residuals =
      CreateDefaultCeresBundleAdjuster(
          ba_options, mixed_config, plain_reconstruction)
          ->Problem()
          ->NumResidualBlocks();

  ba_options.pose_prior.use_position = true;
  ba_options.pose_prior.position_alignment_ransac.random_seed = 0;
  auto adjuster = CreateDefaultCeresBundleAdjuster(
      ba_options, mixed_config, reconstruction, scene.priors);
  // The 2 priors of the variable frame are too few for the alignment, so it
  // must also use the priors of the constant frames.
  EXPECT_TRUE(adjuster->NormalizedFromMetric().has_value());
  // 2 cameras in the variable frame.
  EXPECT_EQ(adjuster->Problem()->NumResidualBlocks(), plain_num_residuals + 2);

  const Reconstruction aligned_reconstruction = reconstruction;
  ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
  for (const frame_t frame_id : constant_frame_ids) {
    EXPECT_THAT(
        reconstruction.Frame(frame_id).RigFromWorld(),
        Rigid3dNear(aligned_reconstruction.Frame(frame_id).RigFromWorld(),
                    kConstantPoseVarEps,
                    kConstantPoseVarEps));
  }
  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.5,
                                 /*max_proj_center_error=*/0.08,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02,
                                 /*align=*/false));
}

TEST(DefaultBundleAdjuster, PosePriorDuplicatePriorsThrow) {
  PosePriorScene scene = SynthesizePosePriorScene(
      /*num_cameras_per_rig=*/1, /*num_frames_per_rig=*/3, /*num_points3D=*/20);
  scene.priors.pose_priors.push_back(scene.priors.pose_priors.back());
  BundleAdjustmentOptions ba_options;
  ba_options.pose_prior.use_position = true;
  EXPECT_THAT(
      [&]() {
        CreateDefaultBundleAdjuster(
            ba_options, scene.config, scene.gt_reconstruction, scene.priors);
      },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("Duplicate pose prior")));
}

TEST(DefaultBundleAdjuster, PosePriorWGS84ConvertedToENU) {
  PosePriorScene scene = SynthesizePosePriorScene(
      /*num_cameras_per_rig=*/1, /*num_frames_per_rig=*/6, /*num_points3D=*/80);
  std::vector<PosePrior>& pose_priors = scene.priors.pose_priors;

  // Express the ground truth in the ENU frame anchored at the first prior and
  // the priors in WGS84.
  const Eigen::Vector3d origin_shift = -pose_priors[0].position;
  scene.gt_reconstruction.Transform(
      Sim3d(1.0, Eigen::Quaterniond::Identity(), origin_shift));
  std::vector<Eigen::Vector3d> enu_positions;
  enu_positions.reserve(pose_priors.size());
  for (const PosePrior& prior : pose_priors) {
    enu_positions.push_back(prior.position + origin_shift);
  }
  const std::vector<Eigen::Vector3d> wgs84_positions =
      GPSTransform(GPSTransform::Ellipsoid::WGS84)
          .ENUToEllipsoid(enu_positions,
                          /*ref_lat=*/47.3769,
                          /*ref_lon=*/8.5417,
                          /*ref_alt=*/408.0);
  for (size_t i = 0; i < pose_priors.size(); ++i) {
    pose_priors[i].position = wgs84_positions[i];
    pose_priors[i].coordinate_system = PosePrior::CoordinateSystem::WGS84;
    pose_priors[i].position_covariance = 1e-2 * Eigen::Matrix3d::Identity();
  }

  // The ENU origin is the first prior even if its image is not optimized.
  scene.config.RemoveImage(pose_priors[0].corr_data_id.id);

  // Perturb input reconstruction into an arbitrary unaligned frame.
  Reconstruction reconstruction = scene.gt_reconstruction;
  reconstruction.Transform(Sim3d(
      0.25,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.6, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(-10.0, 20.0, 5.0)));

  BundleAdjustmentOptions ba_options;
  ba_options.pose_prior.use_position = true;
  ba_options.pose_prior.position_alignment_ransac.random_seed = 0;
  auto adjuster = CreateDefaultBundleAdjuster(
      ba_options, scene.config, reconstruction, scene.priors);
  ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.05,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.02,
                                 /*align=*/false));

  // Mixed coordinate systems are rejected, even for priors of images that are
  // not optimized.
  pose_priors[0].coordinate_system = PosePrior::CoordinateSystem::CARTESIAN;
  EXPECT_THAT(
      [&]() {
        CreateDefaultBundleAdjuster(
            ba_options, scene.config, reconstruction, scene.priors);
      },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("Inconsistent coordinate systems")));
}

TEST(DefaultBundleAdjuster, PosePriorOverwriteCovarianceAndAnisotropicStddev) {
  PosePriorScene scene = SynthesizePosePriorScene(/*num_cameras_per_rig=*/1,
                                                  /*num_frames_per_rig=*/6,
                                                  /*num_points3D=*/80);

  // Corrupt the Z coordinate of the priors and give them bogus covariances.
  // Overwriting the covariances with an anisotropic stddev (tight XY, loose Z)
  // must still recover XY.
  const Eigen::Matrix3d bogus_cov = 1e8 * Eigen::Matrix3d::Identity();
  for (size_t i = 0; i < scene.priors.pose_priors.size(); ++i) {
    scene.priors.pose_priors[i].position.z() += (i % 2 == 0 ? 5.0 : -5.0);
    scene.priors.pose_priors[i].position_covariance = bogus_cov;
  }

  Reconstruction reconstruction = scene.gt_reconstruction;
  SyntheticNoiseOptions noise_options;
  noise_options.point3D_stddev = 0.01;
  noise_options.rig_from_world_rotation_stddev = 0.1;
  noise_options.rig_from_world_translation_stddev = 0.005;
  SynthesizeNoise(noise_options, &reconstruction);

  BundleAdjustmentOptions ba_options;
  ba_options.pose_prior.use_position = true;
  ba_options.pose_prior.overwrite_position_covariance = true;
  ba_options.pose_prior.position_stddev = Eigen::Vector3d(0.02, 0.02, 100.0);
  ba_options.pose_prior.position_alignment_ransac.random_seed = 0;

  auto adjuster = CreateDefaultBundleAdjuster(
      ba_options, scene.config, reconstruction, scene.priors);
  ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());

  for (const image_t image_id : scene.gt_reconstruction.RegImageIds()) {
    const Eigen::Vector3d gt_center =
        scene.gt_reconstruction.Image(image_id).ProjectionCenter();
    const Eigen::Vector3d est_center =
        reconstruction.Image(image_id).ProjectionCenter();
    EXPECT_LT((gt_center.head<2>() - est_center.head<2>()).norm(), 0.05);
  }
}

TEST(DefaultBundleAdjuster,
     MetricNormalizationPreservesMetricFrameOutsideSolve) {
  PosePriorScene scene = SynthesizePosePriorScene(
      /*num_cameras_per_rig=*/1, /*num_frames_per_rig=*/5, /*num_points3D=*/60);
  std::vector<PosePrior>& pose_priors = scene.priors.pose_priors;

  // Offset and scale ground-truth metric scene away from the origin so leaving
  // the reconstruction centered would fail non-aligned metric comparisons.
  const Sim3d metric_from_synth(50.0,
                                Eigen::Quaterniond::Identity(),
                                Eigen::Vector3d(100.0, -200.0, 30.0));
  scene.gt_reconstruction.Transform(metric_from_synth);

  for (PosePrior& prior : pose_priors) {
    prior.position = metric_from_synth * prior.position;
    prior.position_covariance =
        (metric_from_synth.scale() * metric_from_synth.scale() * 1e-4) *
        Eigen::Matrix3d::Identity();
  }

  BundleAdjustmentOptions ba_options;
  ba_options.refine_focal_length = false;
  ba_options.refine_extra_params = false;
  ba_options.pose_prior.use_position = true;
  ba_options.pose_prior.position_stddev =
      Eigen::Vector3d::Constant(metric_from_synth.scale() * 1e-2);
  ba_options.pose_prior.position_alignment_ransac.random_seed = 0;

  Reconstruction reconstruction = scene.gt_reconstruction;
  SyntheticNoiseOptions noise_options;
  noise_options.point3D_stddev = 0.005 * metric_from_synth.scale();
  noise_options.rig_from_world_rotation_stddev = 0.3;
  noise_options.rig_from_world_translation_stddev =
      0.005 * metric_from_synth.scale();
  SynthesizeNoise(noise_options, &reconstruction);
  reconstruction.Transform(Sim3d(
      0.2,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(-10.0, 20.0, 5.0)));

  auto adjuster = CreateDefaultCeresBundleAdjuster(
      ba_options, scene.config, reconstruction, scene.priors);
  // Immediately after construction (before Solve()), `reconstruction` is
  // already in the aligned metric frame rather than the internal normalized
  // frame, and NormalizedFromMetric() exposes the centering transform.
  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/10.0,
                                 /*max_proj_center_error=*/50.0,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0,
                                 /*align=*/false));
  const Eigen::Vector3d centroid = reconstruction.ComputeCentroid(
      /*min_percentile=*/0.1, /*max_percentile=*/0.9, /*use_images=*/true);
  ASSERT_GT(centroid.norm(), 50.0);
  ASSERT_TRUE(adjuster->NormalizedFromMetric().has_value());
  EXPECT_THAT(*adjuster->NormalizedFromMetric(),
              Sim3dNear(Sim3d(1.0, Eigen::Quaterniond::Identity(), -centroid),
                        1e-6,
                        1e-6,
                        1e-6));

  ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
  const Reconstruction after_first_solve = reconstruction;

  // Calling Solve() multiple times re-normalizes and restores cleanly without
  // drifting out of the metric frame.
  ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
  EXPECT_THAT(after_first_solve,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/1e-3,
                                 /*max_proj_center_error=*/1e-3,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0,
                                 /*align=*/false));
  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-2,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0,
                                 /*align=*/false));

  // Non-SPD covariances fail loudly while RestoreMetricGuard restores the
  // metric frame during stack unwinding.
  BundleAdjustmentPriors bad_priors = scene.priors;
  bad_priors.pose_priors.front().position_covariance = Eigen::Matrix3d::Zero();
  EXPECT_THAT(
      [&]() {
        CreateDefaultBundleAdjuster(
            ba_options, scene.config, reconstruction, bad_priors);
      },
      testing::ThrowsMessage<std::invalid_argument>(testing::HasSubstr(
          "Covariance matrix is not symmetric positive definite")));
  EXPECT_THAT(scene.gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/1e-2,
                                 /*max_proj_center_error=*/1e-2,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0,
                                 /*align=*/false));
}

TEST(DefaultBundleAdjuster, LocalValidation) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 20;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  point3D_t shared_point3D_id = kInvalidPoint3DId;
  FlatHashMap<image_t, point2D_t> point2D_idxs;
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    if (point3D.track.Length() == 3) {
      shared_point3D_id = point3D_id;
      for (const auto& track_el : point3D.track.Elements()) {
        point2D_idxs[track_el.image_id] = track_el.point2D_idx;
      }
      break;
    }
  }
  ASSERT_EQ(point2D_idxs.size(), 3);

  // Corrupting an image outside the BA config should not trigger a failure.
  {
    Reconstruction copy = reconstruction;
    copy.Image(3).ResetFramePtr();
    EXPECT_FALSE(copy.IsValid());

    BundleAdjustmentConfig config;
    config.AddImage(1);
    config.AddImage(2);
    config.SetConstantRigFromWorldPose(copy.Image(1).FrameId());

    auto bundle_adjuster = CreateDefaultCeresBundleAdjuster(
        BundleAdjustmentOptions(), config, copy);
    EXPECT_NE(bundle_adjuster->Solve()->termination_type,
              BundleAdjustmentTerminationType::FAILURE);
  }

  const auto expect_invalid = [&](std::initializer_list<image_t> image_ids,
                                  std::initializer_list<point3D_t> variable_ids,
                                  const auto& corrupt) {
    Reconstruction copy = reconstruction;
    corrupt(copy);
    BundleAdjustmentConfig config;
    for (const image_t id : image_ids) {
      config.AddImage(id);
    }
    for (const point3D_t id : variable_ids) {
      config.AddVariablePoint(id);
    }
    EXPECT_THROW(CreateDefaultCeresBundleAdjuster(
                     BundleAdjustmentOptions(), config, copy),
                 std::invalid_argument);
  };

  // Missing frame pointer or frame pose on a configured image.
  expect_invalid(
      {1, 2}, {}, [](Reconstruction& copy) { copy.Image(1).ResetFramePtr(); });
  expect_invalid({1, 2}, {}, [](Reconstruction& copy) {
    copy.DeRegisterFrame(copy.Image(1).FrameId());
  });

  // Mismatched camera pointer on configured and external images.
  const auto mismatch_camera = [&](const image_t image_id) {
    return [&, image_id](Reconstruction& copy) {
      copy.Image(image_id).SetCameraPtr(
          &reconstruction.Camera(copy.Image(image_id).CameraId()));
    };
  };
  expect_invalid({1, 2}, {}, mismatch_camera(1));
  expect_invalid({1}, {shared_point3D_id}, mismatch_camera(2));

  // Broken point3D -> point2D track reference on external and configured
  // images.
  const auto reset_obs = [&](const image_t image_id) {
    return [&, image_id](Reconstruction& copy) {
      copy.Image(image_id).ResetPoint3DForPoint2D(point2D_idxs.at(image_id));
    };
  };
  expect_invalid({1}, {shared_point3D_id}, reset_obs(2));
  expect_invalid({1, 2}, {shared_point3D_id}, reset_obs(1));

  // Stale point2D -> point3D reference across variable-point BA, image-only BA
  // matching track length (would drop external obs), and exceeding track
  // length.
  const auto drop_track_el = [&](Reconstruction& copy) {
    copy.Point3D(shared_point3D_id).track.DeleteElement(1, point2D_idxs.at(1));
  };
  expect_invalid({1, 2}, {shared_point3D_id}, drop_track_el);
  expect_invalid({1, 2}, {}, drop_track_el);
  expect_invalid({1, 2, 3}, {}, drop_track_el);

  // Corrupted or non-finite camera parameters must be rejected before indexing.
  expect_invalid({1, 2}, {}, [](Reconstruction& copy) {
    copy.Camera(copy.Image(1).CameraId()).params.resize(1);
  });
  expect_invalid({1, 2}, {}, [](Reconstruction& copy) {
    copy.Camera(copy.Image(1).CameraId()).params[0] =
        std::numeric_limits<double>::quiet_NaN();
  });
}

TEST(DefaultBundleAdjuster, BoundCameraParams) {
  auto make_scene = [](const CameraModelId model_id,
                       const std::vector<double>& camera_params) {
    Reconstruction reconstruction;
    SyntheticDatasetOptions synth_options;
    synth_options.num_rigs = 1;
    synth_options.num_cameras_per_rig = 1;
    synth_options.num_frames_per_rig = 5;
    synth_options.num_points3D = 80;
    synth_options.camera_model_id = model_id;
    synth_options.camera_width = 1600;
    synth_options.camera_height = 1200;
    synth_options.camera_params = camera_params;
    SynthesizeDataset(synth_options, &reconstruction);
    SyntheticNoiseOptions noise_options;
    noise_options.point2D_stddev = 2.0;
    SynthesizeNoise(noise_options, &reconstruction);

    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }
    return std::pair(std::move(reconstruction), std::move(config));
  };

  // Both refine_principal_point = false (SubsetManifold + bounds) and true.
  for (const bool refine_principal_point : {false, true}) {
    auto [reconstruction, config] =
        make_scene(SimpleRadialCameraModel::model_id, {1000, 800, 600, 0.05});
    Camera& camera = reconstruction.Camera(1);
    // Start outside the tight bounds to verify pre-solve clamping as well.
    camera.params[0] = 2000.0;
    camera.params[3] = 0.5;
    if (refine_principal_point) {
      camera.params[1] = 2000.0;
    }

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.refine_principal_point = refine_principal_point;
    options.camera_bounds.enabled = true;
    options.camera_bounds.min_focal_length_ratio = 0.5;
    options.camera_bounds.max_focal_length_ratio = 0.7;
    options.camera_bounds.max_extra_param = 0.02;

    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());

    const CameraParamBounds bounds =
        camera.ParamsBounds(options.camera_bounds.min_focal_length_ratio,
                            options.camera_bounds.max_focal_length_ratio,
                            options.camera_bounds.max_extra_param);
    EXPECT_GE(camera.params[0], bounds.lower[0]);
    EXPECT_LE(camera.params[0], bounds.upper[0]);
    EXPECT_GE(camera.params[3], bounds.lower[3]);
    EXPECT_LE(camera.params[3], bounds.upper[3]);
    if (refine_principal_point) {
      EXPECT_GE(camera.params[1], bounds.lower[1]);
      EXPECT_LE(camera.params[1], bounds.upper[1]);
      EXPECT_GE(camera.params[2], bounds.lower[2]);
      EXPECT_LE(camera.params[2], bounds.upper[2]);
    } else {
      EXPECT_DOUBLE_EQ(camera.params[1], 800.0);
      EXPECT_DOUBLE_EQ(camera.params[2], 600.0);
    }
  }

  // Degenerate bound interval (max_extra_param == 0): must clamp k1 to 0 and
  // hold it constant rather than leaving it unconstrained.
  {
    auto [reconstruction, config] =
        make_scene(SimpleRadialCameraModel::model_id, {1000, 800, 600, 0.25});
    Camera& camera = reconstruction.Camera(1);
    camera.params[3] = 0.1;

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.camera_bounds.enabled = true;
    options.camera_bounds.max_extra_param = 0.0;

    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_DOUBLE_EQ(camera.params[3], 0.0);
  }

  // Constant cameras are neither clamped nor bounded.
  {
    auto [reconstruction, config] =
        make_scene(SimpleRadialCameraModel::model_id, {1000, 800, 600, 0.0});
    Camera& camera = reconstruction.Camera(1);
    camera.params[3] = 0.5;
    config.SetConstantCamIntrinsics(1);

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.camera_bounds.enabled = true;
    options.camera_bounds.max_extra_param = 0.01;

    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_DOUBLE_EQ(camera.params[3], 0.5);
  }

  // EUCM: valid bounds keep alpha in [0, min(1, m)] and beta in
  // [max(1e-6, 1 - m), 1 + m], allowing beta > 1 and singleton pinhole bounds
  // at max_extra_param == 0.
  {
    auto [reconstruction, config] =
        make_scene(EUCMCameraModel::model_id, {500, 500, 800, 600, 0.5, 1.3});
    Camera& camera = reconstruction.Camera(1);
    camera.params[4] = -0.5;
    camera.params[5] = -0.5;

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.camera_bounds.enabled = true;

    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_GE(camera.params[4], 0.0);
    EXPECT_LE(camera.params[4], 1.0);
    EXPECT_GE(camera.params[5], 1e-6);
    EXPECT_LE(camera.params[5], 2.0);
    EXPECT_GT(camera.params[5], 1.0);
    EXPECT_FALSE(
        camera.HasBogusParams(options.camera_bounds.min_focal_length_ratio,
                              options.camera_bounds.max_focal_length_ratio,
                              options.camera_bounds.max_extra_param));

    // max_extra_param == 0 pins EUCM to the pinhole neutral point (0, 1).
    options.camera_bounds.max_extra_param = 0.0;
    auto pinned_adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    ASSERT_TRUE(pinned_adjuster->Solve()->IsSolutionUsable());
    EXPECT_DOUBLE_EQ(camera.params[4], 0.0);
    EXPECT_DOUBLE_EQ(camera.params[5], 1.0);

    // Zero-sized perspective camera has infeasible focal bounds and fails
    // loudly without mutating camera parameters, even when focal length is
    // held constant.
    options.camera_bounds.max_extra_param = kDefaultMaxExtraParam;
    camera.width = 0;
    camera.height = 0;
    camera.params[4] = -0.5;
    const std::vector<double> params_before_throw = camera.params;
    EXPECT_THROW(
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
    EXPECT_EQ(camera.params, params_before_throw);
    options.refine_focal_length = false;
    EXPECT_THROW(
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction),
        std::invalid_argument);
    EXPECT_EQ(camera.params, params_before_throw);
  }

  // SKEWED_PINHOLE: pixel-scale skew must not be clamped to [-1, 1] px.
  {
    auto [reconstruction, config] = make_scene(
        SkewedPinholeCameraModel::model_id, {1000, 1000, 800, 600, 50.0});

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.camera_bounds.enabled = true;

    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_NEAR(reconstruction.Camera(1).params[4], 50.0, 5.0);
  }
}

TEST(DefaultBundleAdjuster, CameraParamsPriors) {
  auto make_scene = [](const CameraModelId model_id,
                       const std::vector<double>& camera_params) {
    Reconstruction reconstruction;
    SyntheticDatasetOptions synth_options;
    synth_options.num_rigs = 1;
    synth_options.num_cameras_per_rig = 1;
    synth_options.num_frames_per_rig = 4;
    synth_options.num_points3D = 40;
    synth_options.camera_model_id = model_id;
    synth_options.camera_width = 1600;
    synth_options.camera_height = 1200;
    synth_options.camera_params = camera_params;
    synth_options.camera_has_prior_focal_length = true;
    SynthesizeDataset(synth_options, &reconstruction);

    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }
    return std::pair(std::move(reconstruction), std::move(config));
  };

  // Separate per-group residual blocks, anchored focal prior via
  // BundleAdjustmentPriors, and skipping when has_prior_focal_length is false.
  {
    // Synthesize with off-center principal point and non-zero distortion, and
    // anchor focal length at 1150 != GT 1000 so all three priors must pull
    // away from the noiseless reprojection optimum.
    auto [reconstruction, config] =
        make_scene(SimpleRadialCameraModel::model_id, {1000, 840, 560, 0.1});
    Camera anchor_camera = reconstruction.Camera(1);
    anchor_camera.params[0] = 1150.0;

    BundleAdjustmentOptions base_options;
    base_options.print_summary = false;
    base_options.refine_principal_point = true;
    const int base_blocks =
        CreateDefaultCeresBundleAdjuster(base_options, config, reconstruction)
            ->Problem()
            ->NumResidualBlocks();

    BundleAdjustmentOptions options = base_options;
    options.camera_prior.focal_length_stddev = 1e-4;
    options.camera_prior.principal_point_stddev = 1e-4;
    options.camera_prior.extra_params_stddev = 1e-4;
    options.ceres->prior_camera_loss_function_type =
        CeresLossFunctionType::HUBER;
    options.ceres->prior_camera_loss_scale = 2.0;

    BundleAdjustmentPriors priors;
    priors.camera_priors.emplace(1, anchor_camera);

    auto adjuster = CreateDefaultCeresBundleAdjuster(
        options, config, reconstruction, priors);
    // One residual block per active parameter group (focal, pp, extra).
    EXPECT_EQ(adjuster->Problem()->NumResidualBlocks(), base_blocks + 3);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_NEAR(reconstruction.Camera(1).params[0], 1150.0, 2.0);
    EXPECT_NEAR(reconstruction.Camera(1).params[1], 800.0, 2.0);
    EXPECT_NEAR(reconstruction.Camera(1).params[2], 600.0, 2.0);
    EXPECT_NEAR(reconstruction.Camera(1).params[3], 0.0, 1e-2);

    // Without prior focal length flag, focal prior residual is skipped while
    // principal point and extra parameter priors are still added.
    priors.camera_priors.at(1).source = CameraSource::GUESS;
    auto adjuster_no_focal_prior = CreateDefaultCeresBundleAdjuster(
        options, config, reconstruction, priors);
    EXPECT_EQ(adjuster_no_focal_prior->Problem()->NumResidualBlocks(),
              base_blocks + 2);

    // Mismatched prior camera resolution fails loudly.
    priors.camera_priors.at(1) = anchor_camera;
    priors.camera_priors.at(1).width = 800;
    EXPECT_THROW(CreateDefaultCeresBundleAdjuster(
                     options, config, reconstruction, priors),
                 std::invalid_argument);

    // Mismatched prior camera model fails loudly.
    priors.camera_priors.at(1) =
        Camera::CreateFromModelId(1,
                                  PinholeCameraModel::model_id,
                                  1000.0,
                                  1600,
                                  1200,
                                  CameraSource::USER);
    EXPECT_THROW(CreateDefaultCeresBundleAdjuster(
                     options, config, reconstruction, priors),
                 std::invalid_argument);
  }

  // EUCM extra parameter prior pulls toward model defaults (alpha=0, beta=1).
  {
    auto [reconstruction, config] =
        make_scene(EUCMCameraModel::model_id, {1000, 1000, 800, 600, 0.3, 0.6});

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.camera_prior.extra_params_stddev = 1e-4;

    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_NEAR(reconstruction.Camera(1).params[4], 0.0, 1e-2);
    EXPECT_NEAR(reconstruction.Camera(1).params[5], 1.0, 1e-2);
  }

  // SKEWED_PINHOLE: extra_params_stddev is in dimensionless shear (s / f), so
  // stddev=0.1 corresponds to 100 px at f=1000 and allows a 50 px skew without
  // collapsing it to 0.
  {
    auto [reconstruction, config] = make_scene(
        SkewedPinholeCameraModel::model_id, {1000, 1000, 800, 600, 50.0});

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.camera_prior.extra_params_stddev = 0.1;

    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_NEAR(reconstruction.Camera(1).params[4], 50.0, 2.0);
  }

  // Combined with camera_bounds: degenerate max_extra_param == 0 pins k1
  // constant and skips adding a redundant extra-param prior residual.
  {
    auto [reconstruction, config] =
        make_scene(SimpleRadialCameraModel::model_id, {1000, 800, 600, 0.1});

    BundleAdjustmentOptions base_options;
    base_options.print_summary = false;
    const int base_blocks =
        CreateDefaultCeresBundleAdjuster(base_options, config, reconstruction)
            ->Problem()
            ->NumResidualBlocks();

    BundleAdjustmentOptions options = base_options;
    options.camera_bounds.enabled = true;
    options.camera_bounds.max_extra_param = 0.0;
    options.camera_prior.extra_params_stddev = 0.1;

    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    EXPECT_EQ(adjuster->Problem()->NumResidualBlocks(), base_blocks);
    ASSERT_TRUE(adjuster->Solve()->IsSolutionUsable());
    EXPECT_DOUBLE_EQ(reconstruction.Camera(1).params[3], 0.0);
  }

  // Combined with camera_bounds: a prior focal length outside [lower, upper]
  // is clamped into the feasible box, and a non-finite prior fails loudly.
  {
    // Upper bound at ratio 0.7 * 1600 = 1120; synthesize at 1120 so
    // reprojection cost is zero there and total cost is zero iff the prior
    // target (2000) was clamped to 1120.
    auto [reconstruction, config] =
        make_scene(SimpleRadialCameraModel::model_id, {1120, 800, 600, 0.0});
    Camera prior_camera = reconstruction.Camera(1);
    prior_camera.params[0] = 2000.0;
    BundleAdjustmentPriors priors;
    priors.camera_priors.emplace(1, prior_camera);

    BundleAdjustmentOptions options;
    options.print_summary = false;
    options.camera_bounds.enabled = true;
    options.camera_bounds.min_focal_length_ratio = 0.5;
    options.camera_bounds.max_focal_length_ratio = 0.7;
    options.camera_prior.focal_length_stddev = 1e-3;

    auto adjuster = CreateDefaultCeresBundleAdjuster(
        options, config, reconstruction, priors);
    double cost = -1.0;
    ASSERT_TRUE(adjuster->Problem()->Evaluate(
        ceres::Problem::EvaluateOptions(), &cost, nullptr, nullptr, nullptr));
    EXPECT_NEAR(cost, 0.0, 1e-12);

    // Invalid prior must throw without mutating out-of-bounds camera params.
    reconstruction.Camera(1).params[0] = 5000.0;
    const std::vector<double> params_before_throw =
        reconstruction.Camera(1).params;
    priors.camera_priors.at(1).params[0] =
        std::numeric_limits<double>::infinity();
    EXPECT_THROW(CreateDefaultCeresBundleAdjuster(
                     options, config, reconstruction, priors),
                 std::invalid_argument);
    EXPECT_EQ(reconstruction.Camera(1).params, params_before_throw);
  }

  // num_reprojection_observations excludes both camera and pose priors.
  {
    auto [recon_base, config_base] =
        make_scene(SimpleRadialCameraModel::model_id, {1000, 800, 600, 0.1});
    auto recon_priors = recon_base;
    auto config_priors = config_base;

    BundleAdjustmentOptions base_options;
    base_options.print_summary = false;
    const auto base_summary =
        CreateDefaultCeresBundleAdjuster(base_options, config_base, recon_base)
            ->Solve();
    EXPECT_EQ(base_summary->num_reprojection_observations,
              base_summary->num_residuals / 2);

    BundleAdjustmentOptions prior_options = base_options;
    prior_options.camera_prior.extra_params_stddev = 0.2;
    prior_options.pose_prior.use_position = true;
    BundleAdjustmentPriors priors;
    for (const image_t image_id : recon_priors.RegImageIds()) {
      const Image& image = recon_priors.Image(image_id);
      PosePrior pose_prior;
      pose_prior.corr_data_id = image.DataId();
      pose_prior.position = image.ProjectionCenter();
      pose_prior.position_covariance = Eigen::Matrix3d::Identity();
      pose_prior.coordinate_system = PosePrior::CoordinateSystem::CARTESIAN;
      priors.pose_priors.push_back(std::move(pose_prior));
    }
    const auto prior_summary =
        CreateDefaultCeresBundleAdjuster(
            prior_options, config_priors, recon_priors, priors)
            ->Solve();
    const int expected_extra_residuals =
        1 + 3 * static_cast<int>(priors.pose_priors.size());
    EXPECT_EQ(prior_summary->num_residuals,
              base_summary->num_residuals + expected_extra_residuals);
    EXPECT_EQ(prior_summary->num_reprojection_observations,
              base_summary->num_reprojection_observations);
  }
}

}  // namespace
}  // namespace colmap
