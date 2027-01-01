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

#include <ceres/normal_prior.h>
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
  options.camera_prior.extra_params_weight = 0.0;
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
  options.camera_prior.extra_params_weight = 0.0;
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
  options.camera_prior.extra_params_weight = 0.0;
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
  options.camera_prior.extra_params_weight = 0.0;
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
  options.camera_prior.extra_params_weight = 0.0;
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
  options.camera_prior.extra_params_weight = 0.0;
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
  options.camera_prior.extra_params_weight = 0.0;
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

  // Corrupted camera parameter vector length must be rejected before indexing.
  expect_invalid({1, 2}, {}, [](Reconstruction& copy) {
    copy.Camera(copy.Image(1).CameraId()).params.resize(1);
  });
}

BundleAdjustmentConfig SynthesizeSingleCameraScene(
    Reconstruction* reconstruction,
    CameraModelId model_id = SimpleRadialCameraModel::model_id,
    std::vector<double> camera_params = {}) {
  SetPRNGSeed(0);
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 200;
  synthetic_dataset_options.camera_model_id = model_id;
  if (!camera_params.empty()) {
    synthetic_dataset_options.camera_params = std::move(camera_params);
  }
  SynthesizeDataset(synthetic_dataset_options, reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction->RegImageIds()) {
    config.AddImage(image_id);
  }
  config.SetConstantRigFromWorldPose(1);
  config.SetConstantRigFromWorldPose(2);
  return config;
}

TEST(DefaultBundleAdjuster, BoundCameraParamsActiveWallWithSubsetManifold) {
  // Ground-truth k1 = 0.5 exceeds max_extra_param = 0.3; principal point stays
  // fixed via SubsetManifold while focal length and k1 are bounded and free.
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeSingleCameraScene(&reconstruction,
                                  SimpleRadialCameraModel::model_id,
                                  {1280, 512, 384, 0.5});

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  const double orig_cx = camera.PrincipalPointX();
  const double orig_cy = camera.PrincipalPointY();
  camera.SetFocalLength(100 * std::max(camera.width, camera.height));
  camera.params[camera.ExtraParamsIdxs()[0]] = 5.0;

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_principal_point = false;
  options.camera_bounds.max_extra_param = 0.3;

  // AUTO leaves SimpleRadial unbounded.
  EXPECT_EQ(options.camera_bounds.mode, CameraParamBoundsMode::AUTO);
  {
    auto auto_adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    EXPECT_EQ(auto_adjuster->Problem()->GetParameterUpperBound(
                  camera.params.data(), 3),
              std::numeric_limits<double>::max());
  }

  options.camera_bounds.mode = CameraParamBoundsMode::ON;

  auto adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  ceres::Problem& problem = *adjuster->Problem();
  EXPECT_EQ(ParameterBlockTangentSize(problem, camera.params.data()), 2);
  EXPECT_DOUBLE_EQ(problem.GetParameterLowerBound(camera.params.data(), 0),
                   options.camera_bounds.min_focal_length_ratio *
                       std::max(camera.width, camera.height));
  EXPECT_DOUBLE_EQ(problem.GetParameterUpperBound(camera.params.data(), 3),
                   0.3);

  const auto summary = adjuster->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_DOUBLE_EQ(camera.PrincipalPointX(), orig_cx);
  EXPECT_DOUBLE_EQ(camera.PrincipalPointY(), orig_cy);
  // Stops strictly within the 1% quadratic buffer wall [0.294, 0.300].
  EXPECT_LE(camera.params[camera.ExtraParamsIdxs()[0]], 0.3);
  EXPECT_GT(camera.params[camera.ExtraParamsIdxs()[0]], 0.29);
  EXPECT_FALSE(
      camera.HasBogusParams(options.camera_bounds.min_focal_length_ratio,
                            options.camera_bounds.max_focal_length_ratio,
                            options.camera_bounds.max_extra_param));
}

TEST(DefaultBundleAdjuster, BoundCameraParamsSingletonPinsOnlyCollapsedParam) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeSingleCameraScene(&reconstruction,
                                  SimpleRadialCameraModel::model_id,
                                  {1280, 512, 384, 0.0});

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  camera.SetFocalLength(1500.0);
  camera.params[camera.ExtraParamsIdxs()[0]] = 0.25;

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_principal_point = false;
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  options.camera_bounds.max_extra_param = 0.0;

  auto adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  // Only focal length remains free; principal point + collapsed k1 are fixed.
  EXPECT_EQ(
      ParameterBlockTangentSize(*adjuster->Problem(), camera.params.data()), 1);

  const auto summary = adjuster->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_NEAR(camera.FocalLength(), 1280.0, 1.0);
  EXPECT_DOUBLE_EQ(camera.params[camera.ExtraParamsIdxs()[0]], 0.0);
}

TEST(DefaultBundleAdjuster,
     BoundCameraParamsEUCMObservableAlphaAndBetaAboveOne) {
  // Use wide FOV so EUCM (alpha, beta) are strongly observable, and verify that
  // clamping infeasible starting values still converges to beta > 1.0.
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeSingleCameraScene(&reconstruction,
                                  EUCMCameraModel::model_id,
                                  {500, 500, 512, 384, 0.5, 1.3});

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  camera.params[camera.ExtraParamsIdxs()[0]] = 1.5;
  camera.params[camera.ExtraParamsIdxs()[1]] = 3.0;

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_principal_point = false;
  options.camera_prior.extra_params_weight = 0.0;
  // Default AUTO automatically enables bounds for EUCM.
  EXPECT_EQ(options.camera_bounds.mode, CameraParamBoundsMode::AUTO);

  const auto summary =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction)
          ->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_NEAR(camera.params[camera.ExtraParamsIdxs()[0]], 0.5, 1e-2);
  EXPECT_NEAR(camera.params[camera.ExtraParamsIdxs()[1]], 1.3, 1e-2);
  EXPECT_FALSE(
      camera.HasBogusParams(options.camera_bounds.min_focal_length_ratio,
                            options.camera_bounds.max_focal_length_ratio,
                            options.camera_bounds.max_extra_param));
  // Buffer residuals are excluded from num_reprojection_observations.
  EXPECT_GT(summary->num_residuals, 2 * summary->num_reprojection_observations);
  EXPECT_EQ(summary->num_reprojection_observations,
            static_cast<int>(reconstruction.ComputeNumObservations()));
}

TEST(DefaultBundleAdjuster,
     BoundCameraParamsBufferUnbiasedAtNeutralDefaultsAndWideAngle) {
  // Verify that the asymmetric neutral-aware buffer adds zero residual at:
  // 1. EUCM neutral pinhole default (alpha = 0, beta = 1) even under huge
  //    max_extra_param = 200.0;
  // 2. Wide-angle focal length f = 0.15 * max_size (inside [0.1, 0.2] * max).
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeSingleCameraScene(&reconstruction,
                                  EUCMCameraModel::model_id,
                                  {153.6, 153.6, 512, 384, 0.0, 1.0});
  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_principal_point = false;
  options.camera_bounds.mode = CameraParamBoundsMode::AUTO;
  options.camera_bounds.max_extra_param = 200.0;
  options.camera_prior.extra_params_weight = 0.0;

  auto adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  ceres::Problem& problem = *adjuster->Problem();
  std::vector<ceres::ResidualBlockId> blocks;
  problem.GetResidualBlocksForParameterBlock(camera.params.data(), &blocks);
  int num_buffer_blocks = 0;
  for (const ceres::ResidualBlockId block_id : blocks) {
    std::vector<double*> params;
    problem.GetParameterBlocksForResidualBlock(block_id, &params);
    if (params.size() == 1) {
      ++num_buffer_blocks;
      const ceres::CostFunction* cost =
          problem.GetCostFunctionForResidualBlock(block_id);
      std::vector<double> residuals(cost->num_residuals(), 1.0);
      const double* param_ptrs[1] = {camera.params.data()};
      ASSERT_TRUE(cost->Evaluate(param_ptrs, residuals.data(), nullptr));
      for (const double r : residuals) {
        EXPECT_DOUBLE_EQ(r, 0.0);
      }
    }
  }
  EXPECT_EQ(num_buffer_blocks, 1);
}

ceres::ResidualBlockId FindCameraPriorResidualBlock(ceres::Problem& problem,
                                                    const Camera& camera) {
  std::vector<ceres::ResidualBlockId> blocks;
  problem.GetResidualBlocksForParameterBlock(camera.params.data(), &blocks);
  ceres::ResidualBlockId prior_block = nullptr;
  for (const ceres::ResidualBlockId block : blocks) {
    if (dynamic_cast<const ceres::NormalPrior*>(
            problem.GetCostFunctionForResidualBlock(block)) != nullptr) {
      EXPECT_EQ(prior_block, nullptr);
      prior_block = block;
    }
  }
  return prior_block;
}

TEST(DefaultBundleAdjuster, ExtraParamsPriorUsesDimensionlessL2Residuals) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeSingleCameraScene(&reconstruction,
                                  EUCMCameraModel::model_id,
                                  {800, 1200, 512, 384, 0.2, 0.8});

  BundleAdjustmentOptions options;
  options.camera_prior.extra_params_weight = 10;

  auto adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  ceres::Problem& problem = *adjuster->Problem();
  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);

  ceres::ResidualBlockId prior_block =
      FindCameraPriorResidualBlock(problem, camera);
  ASSERT_NE(prior_block, nullptr);
  EXPECT_EQ(problem.GetLossFunctionForResidualBlock(prior_block), nullptr);

  // Modify in place so camera.params.data() stays unchanged.
  // alpha: 10 * (0.25 - 0.0) = 2.5; beta: 10 * (1.15 - 1.0) = 1.5.
  camera.params[4] = 0.25;
  camera.params[5] = 1.15;
  std::vector<double> residuals(EUCMCameraModel::extra_params_idxs.size());
  double cost = 0;
  ASSERT_TRUE(problem.EvaluateResidualBlock(
      prior_block, false, &cost, residuals.data(), nullptr));
  EXPECT_THAT(residuals,
              testing::Pointwise(testing::DoubleNear(1e-12),
                                 std::vector<double>({2.5, 1.5})));
}

TEST(DefaultBundleAdjuster, ExtraParamsPriorNormalizesSkewedPinholeSkew) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeSingleCameraScene(&reconstruction,
                                  SkewedPinholeCameraModel::model_id,
                                  {800, 1200, 512, 384, 0.0});

  BundleAdjustmentOptions options;
  options.camera_prior.extra_params_weight = 10;

  auto adjuster =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
  ceres::Problem& problem = *adjuster->Problem();
  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);

  ceres::ResidualBlockId prior_block =
      FindCameraPriorResidualBlock(problem, camera);
  ASSERT_NE(prior_block, nullptr);

  // Mean focal length is 1000; skew of 50 px => residual = 10 * (50 / 1000).
  camera.params[4] = 50.0;
  std::vector<double> residuals(
      SkewedPinholeCameraModel::extra_params_idxs.size());
  double cost = 0;
  ASSERT_TRUE(problem.EvaluateResidualBlock(
      prior_block, false, &cost, residuals.data(), nullptr));
  EXPECT_THAT(residuals,
              testing::Pointwise(testing::DoubleNear(1e-12),
                                 std::vector<double>({0.5})));
}

TEST(DefaultBundleAdjuster, ExtraParamsPriorSkipsFrozenOrZeroWeight) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeSingleCameraScene(&reconstruction,
                                  SimpleRadialCameraModel::model_id,
                                  {1280, 512, 384, 0.0});
  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);

  // Zero weight adds no prior block.
  {
    BundleAdjustmentOptions options;
    options.camera_prior.extra_params_weight = 0.0;
    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    EXPECT_EQ(FindCameraPriorResidualBlock(*adjuster->Problem(), camera),
              nullptr);
  }

  // Singleton bound max_extra_param == 0 freezes k1, so no prior block is
  // added even when camera_prior.extra_params_weight > 0.
  {
    BundleAdjustmentOptions options;
    options.camera_bounds.mode = CameraParamBoundsMode::ON;
    options.camera_bounds.max_extra_param = 0.0;
    options.camera_prior.extra_params_weight = 10.0;
    auto adjuster =
        CreateDefaultCeresBundleAdjuster(options, config, reconstruction);
    EXPECT_EQ(FindCameraPriorResidualBlock(*adjuster->Problem(), camera),
              nullptr);
  }
}

TEST(DefaultBundleAdjuster, ExtraParamsPriorPreservesReprojectionObsCount) {
  Reconstruction recon_no_prior;
  const BundleAdjustmentConfig config_no_prior =
      SynthesizeSingleCameraScene(&recon_no_prior,
                                  SimpleRadialCameraModel::model_id,
                                  {1280, 512, 384, 0.1});

  Reconstruction recon_with_prior;
  const BundleAdjustmentConfig config_with_prior =
      SynthesizeSingleCameraScene(&recon_with_prior,
                                  SimpleRadialCameraModel::model_id,
                                  {1280, 512, 384, 0.1});

  BundleAdjustmentOptions opts_no_prior;
  opts_no_prior.print_summary = false;
  opts_no_prior.camera_prior.extra_params_weight = 0.0;
  const auto sum_no_prior = CreateDefaultCeresBundleAdjuster(
                                opts_no_prior, config_no_prior, recon_no_prior)
                                ->Solve();

  BundleAdjustmentOptions opts_with_prior = opts_no_prior;
  opts_with_prior.camera_prior.extra_params_weight = 10.0;
  const auto sum_with_prior =
      CreateDefaultCeresBundleAdjuster(
          opts_with_prior, config_with_prior, recon_with_prior)
          ->Solve();

  EXPECT_EQ(
      sum_with_prior->num_residuals,
      sum_no_prior->num_residuals +
          static_cast<int>(SimpleRadialCameraModel::extra_params_idxs.size()));
  EXPECT_EQ(sum_with_prior->num_reprojection_observations,
            sum_no_prior->num_reprojection_observations);

  // Verify that fully-constant reprojection blocks are excluded from
  // num_reprojection_observations, matching Ceres's reduced residual count.
  Reconstruction recon_const;
  BundleAdjustmentConfig config_const = SynthesizeSingleCameraScene(
      &recon_const, SimpleRadialCameraModel::model_id, {1280, 512, 384, 0.1});
  const camera_t cam_id = recon_const.Cameras().begin()->first;
  config_const.SetConstantCamIntrinsics(cam_id);
  const point3D_t const_pt_id = recon_const.Points3D().begin()->first;
  config_const.AddConstantPoint(const_pt_id);
  for (const image_t image_id : recon_const.RegImageIds()) {
    config_const.SetConstantRigFromWorldPose(
        recon_const.Image(image_id).FrameId());
  }
  const int expected_active_obs =
      static_cast<int>(recon_const.ComputeNumObservations()) -
      static_cast<int>(recon_const.Point3D(const_pt_id).track.Length());

  BundleAdjustmentOptions opts_const;
  opts_const.print_summary = false;
  opts_const.camera_bounds.mode = CameraParamBoundsMode::ON;
  opts_const.camera_prior.extra_params_weight = 10.0;
  const auto sum_const =
      CreateDefaultCeresBundleAdjuster(opts_const, config_const, recon_const)
          ->Solve();
  EXPECT_EQ(sum_const->num_reprojection_observations, expected_active_obs);

  // Verify that active pose priors, bounds buffer residuals, and camera
  // extra-parameter priors are all excluded from num_reprojection_observations.
  Reconstruction recon_all_priors;
  SynthesizeSingleCameraScene(&recon_all_priors,
                              SimpleRadialCameraModel::model_id,
                              {1280, 512, 384, 0.1});
  BundleAdjustmentConfig config_all_priors;
  BundleAdjustmentPriors priors;
  for (const image_t image_id : recon_all_priors.RegImageIds()) {
    config_all_priors.AddImage(image_id);
    PosePrior pose_prior;
    pose_prior.pose_prior_id = image_id;
    pose_prior.corr_data_id = recon_all_priors.Image(image_id).DataId();
    pose_prior.position = recon_all_priors.Image(image_id).ProjectionCenter();
    pose_prior.position_covariance = Eigen::Matrix3d::Identity();
    pose_prior.coordinate_system = PosePrior::CoordinateSystem::CARTESIAN;
    priors.pose_priors.push_back(pose_prior);
  }
  BundleAdjustmentOptions opts_all_priors;
  opts_all_priors.print_summary = false;
  opts_all_priors.pose_prior.use_position = true;
  opts_all_priors.camera_bounds.mode = CameraParamBoundsMode::ON;
  opts_all_priors.camera_prior.extra_params_weight = 10.0;
  auto adjuster_all = CreateDefaultCeresBundleAdjuster(
      opts_all_priors, config_all_priors, recon_all_priors, priors);
  const auto sum_all = adjuster_all->Solve();
  const int total_obs =
      static_cast<int>(recon_all_priors.ComputeNumObservations());
  EXPECT_GT(sum_all->num_residuals, 2 * total_obs);
  EXPECT_EQ(sum_all->num_reprojection_observations, total_obs);
}

TEST(DefaultBundleAdjuster, ExtraParamsPriorPullsEUCMTowardNeutralDefault) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeSingleCameraScene(&reconstruction,
                                  EUCMCameraModel::model_id,
                                  {500, 500, 512, 384, 0.5, 1.3});

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  const size_t alpha_idx = camera.ExtraParamsIdxs()[0];
  const size_t beta_idx = camera.ExtraParamsIdxs()[1];

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  options.camera_prior.extra_params_weight = 1e4;

  const auto summary =
      CreateDefaultCeresBundleAdjuster(options, config, reconstruction)
          ->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_NEAR(camera.params[alpha_idx], 0.0, 0.05);
  EXPECT_NEAR(camera.params[beta_idx], 1.0, 0.05);
}

TEST(OptimizePoints3DWithFixedCameras, MatchesCeres) {
  for (const auto loss_type :
       {CeresLossFunctionType::TRIVIAL, CeresLossFunctionType::SOFT_L1}) {
    for (const auto camera_model_id :
         {CameraModelId::kSimpleRadial, CameraModelId::kOpenCVFisheye}) {
      SetPRNGSeed(123);
      Reconstruction gt_reconstruction;
      SyntheticDatasetOptions synthetic_options;
      synthetic_options.num_rigs = 1;
      synthetic_options.num_cameras_per_rig = 2;
      synthetic_options.num_frames_per_rig = 4;
      synthetic_options.num_points3D = 60;
      synthetic_options.camera_model_id = camera_model_id;
      synthetic_options.camera_params =
          CameraModelInitializeParams(camera_model_id, 500, 1000, 1000);
      SynthesizeDataset(synthetic_options, &gt_reconstruction);
      SyntheticNoiseOptions noise_options;
      noise_options.point2D_stddev = 0.5;
      SynthesizeNoise(noise_options, &gt_reconstruction);

      // Perturb 3D points while keeping cameras and poses fixed.
      Reconstruction noisy = gt_reconstruction;
      std::vector<point3D_t> point3D_ids;
      point3D_ids.reserve(noisy.NumPoints3D());
      for (const auto& [point3D_id, _] : noisy.Points3D()) {
        point3D_ids.push_back(point3D_id);
        noisy.Point3D(point3D_id).xyz +=
            Eigen::Vector3d(RandomGaussian<double>(0.0, 0.05),
                            RandomGaussian<double>(0.0, 0.05),
                            RandomGaussian<double>(0.0, 0.05));
      }

      BundleAdjustmentOptions ba_options;
      ba_options.ceres->loss_function_type = loss_type;
      ba_options.ceres->loss_function_scale = 1.0;
      ba_options.ceres->solver_options.max_num_iterations = 50;

      // Reference: Ceres fixed-camera BA.
      Reconstruction ceres_rec = noisy;
      BundleAdjustmentConfig config;
      for (const point3D_t point3D_id : point3D_ids) {
        config.AddVariablePoint(point3D_id);
      }
      for (const frame_t frame_id : ceres_rec.RegFrameIds()) {
        config.SetConstantRigFromWorldPose(frame_id);
      }
      for (const auto& [camera_id, _] : ceres_rec.Cameras()) {
        config.SetConstantCamIntrinsics(camera_id);
      }
      for (const auto& [_, rig] : ceres_rec.Rigs()) {
        for (const auto& [sensor_id, _] : rig.NonRefSensors()) {
          config.SetConstantSensorFromRigPose(sensor_id);
        }
      }
      auto ceres_ba =
          CreateDefaultCeresBundleAdjuster(ba_options, config, ceres_rec);
      ASSERT_TRUE(ceres_ba->Solve()->IsSolutionUsable());

      // Candidate: parallel 3x3 block-diagonal LM.
      Reconstruction lm_rec = noisy;
      OptimizePoints3DWithFixedCameras(point3D_ids, ba_options, 4, lm_rec);

      for (const point3D_t point3D_id : point3D_ids) {
        EXPECT_LT(
            (lm_rec.Point3D(point3D_id).xyz - ceres_rec.Point3D(point3D_id).xyz)
                .norm(),
            1e-4)
            << "point3D_id=" << point3D_id;
      }
    }
  }
}

TEST(OptimizePoints3DWithFixedCameras, OptionsAndParallelChunks) {
  SetPRNGSeed(456);
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_options;
  synthetic_options.num_rigs = 1;
  synthetic_options.num_cameras_per_rig = 1;
  synthetic_options.num_frames_per_rig = 4;
  synthetic_options.num_points3D = 2200;
  SynthesizeDataset(synthetic_options, &reconstruction);
  SyntheticNoiseOptions noise_options;
  noise_options.point2D_stddev = 0.5;
  SynthesizeNoise(noise_options, &reconstruction);

  std::vector<point3D_t> point3D_ids;
  point3D_ids.reserve(reconstruction.NumPoints3D());
  for (const auto& [point3D_id, _] : reconstruction.Points3D()) {
    point3D_ids.push_back(point3D_id);
    reconstruction.Point3D(point3D_id).xyz +=
        Eigen::Vector3d(0.03, -0.02, 0.04);
  }

  // refine_points3D = false leaves all points untouched.
  {
    Reconstruction copy = reconstruction;
    BundleAdjustmentOptions options;
    options.refine_points3D = false;
    OptimizePoints3DWithFixedCameras(point3D_ids, options, 4, copy);
    for (const point3D_t id : point3D_ids) {
      EXPECT_EQ(copy.Point3D(id).xyz, reconstruction.Point3D(id).xyz);
    }
  }

  // check_if_stopped returning true stops immediately.
  {
    Reconstruction copy = reconstruction;
    BundleAdjustmentOptions options;
    options.check_if_stopped = []() { return true; };
    OptimizePoints3DWithFixedCameras(point3D_ids, options, 1, copy);
    for (const point3D_t id : point3D_ids) {
      EXPECT_EQ(copy.Point3D(id).xyz, reconstruction.Point3D(id).xyz);
    }
  }

  // Parallel (> 2048 points) matches single-threaded identically.
  Reconstruction single_rec = reconstruction;
  Reconstruction parallel_rec = reconstruction;
  BundleAdjustmentOptions options;
  OptimizePoints3DWithFixedCameras(point3D_ids, options, 1, single_rec);
  OptimizePoints3DWithFixedCameras(point3D_ids, options, 4, parallel_rec);
  for (const point3D_t id : point3D_ids) {
    EXPECT_EQ(parallel_rec.Point3D(id).xyz, single_rec.Point3D(id).xyz);
  }
}

}  // namespace
}  // namespace colmap
