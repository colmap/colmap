// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment.h"

#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/estimators/bundle_adjustment_cunls.h"
#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/models.h"

#if defined(CASPAR_ENABLED) || defined(COLMAP_CUNLS_ENABLED)
#include "colmap/util/cuda.h"
#endif

#include <limits>

#include <gtest/gtest.h>

namespace colmap {
namespace {

constexpr double kConstantPoseVarEps = 1e-9;

void ExpectVariableCamera(const Camera& camera, const Camera& orig_camera) {
  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];
  EXPECT_NE(camera.params[focal_length_idx],
            orig_camera.params[focal_length_idx]);
  EXPECT_NE(camera.params[extra_param_idx],
            orig_camera.params[extra_param_idx]);
}

void ExpectConstantCamera(const Camera& camera, const Camera& orig_camera) {
  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];
  EXPECT_EQ(camera.params[focal_length_idx],
            orig_camera.params[focal_length_idx]);
  EXPECT_EQ(camera.params[extra_param_idx],
            orig_camera.params[extra_param_idx]);
}

void ExpectVariableCamFromWorld(const Image& image, const Image& orig_image) {
  EXPECT_THAT(image.CamFromWorld(),
              testing::Not(Rigid3dEq(orig_image.CamFromWorld())));
}

void ExpectConstantCamFromWorld(const Image& image, const Image& orig_image) {
  EXPECT_THAT(
      image.CamFromWorld(),
      Rigid3dNear(
          orig_image.CamFromWorld(), kConstantPoseVarEps, kConstantPoseVarEps));
}

void ExpectVariablePoint(const Point3D& point, const Point3D& orig_point) {
  EXPECT_NE(point.xyz, orig_point.xyz);
}

void ExpectConstantPoint(const Point3D& point, const Point3D& orig_point) {
  EXPECT_EQ(point.xyz, orig_point.xyz);
}

std::vector<BundleAdjustmentBackend> BundleAdjustmentBackends() {
  std::vector<BundleAdjustmentBackend> backends = {
      BundleAdjustmentBackend::CERES};
#ifdef CASPAR_ENABLED
  backends.push_back(BundleAdjustmentBackend::CASPAR);
#endif
#ifdef COLMAP_CUNLS_ENABLED
  backends.push_back(BundleAdjustmentBackend::CUNLS);
#endif
  return backends;
}

TEST(BundleAdjustmentOptions, Copy) {
  BundleAdjustmentOptions options;
  options.refine_focal_length = false;
  options.refine_principal_point = true;
  options.min_track_length = 5;
  options.camera_prior.extra_params_weight = 3.5;
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  options.camera_bounds.min_focal_length_ratio = 0.2;
  options.camera_bounds.max_focal_length_ratio = 5.0;
  options.camera_bounds.max_extra_param = 0.5;
  options.ceres->solver_options.max_num_iterations = 42;

  BundleAdjustmentOptions copy = options;

  // Verify fields are copied
  EXPECT_EQ(copy.refine_focal_length, false);
  EXPECT_EQ(copy.refine_principal_point, true);
  EXPECT_EQ(copy.min_track_length, 5);
  EXPECT_EQ(copy.camera_prior.extra_params_weight, 3.5);
  EXPECT_EQ(copy.camera_bounds.mode, CameraParamBoundsMode::ON);
  EXPECT_EQ(copy.camera_bounds.min_focal_length_ratio, 0.2);
  EXPECT_EQ(copy.camera_bounds.max_focal_length_ratio, 5.0);
  EXPECT_EQ(copy.camera_bounds.max_extra_param, 0.5);
  EXPECT_EQ(copy.ceres->solver_options.max_num_iterations, 42);

  // Verify deep copy of shared_ptr (different pointer instances)
  EXPECT_NE(options.ceres.get(), copy.ceres.get());
  EXPECT_NE(options.cunls.get(), copy.cunls.get());
}

TEST(BundleAdjustmentOptions, PriorCheck) {
  BundleAdjustmentOptions options;
  EXPECT_TRUE(options.Check());

  options.pose_prior.position_stddev = Eigen::Vector3d(0.0, 1.0, 1.0);
  EXPECT_FALSE(options.pose_prior.Check());
  EXPECT_FALSE(options.Check());

  options.pose_prior.position_stddev =
      Eigen::Vector3d(1.0, std::numeric_limits<double>::quiet_NaN(), 1.0);
  EXPECT_FALSE(options.pose_prior.Check());
  EXPECT_FALSE(options.Check());

  options.pose_prior.position_stddev = Eigen::Vector3d::Ones();
  EXPECT_TRUE(options.pose_prior.Check());
  EXPECT_TRUE(options.Check());

  options.pose_prior.use_position = true;
  options.backend = BundleAdjustmentBackend::CASPAR;
  EXPECT_FALSE(options.Check());
  options.backend = BundleAdjustmentBackend::CERES;
  EXPECT_TRUE(options.Check());

  options.ceres->prior_position_loss_scale = 0.0;
  EXPECT_FALSE(options.Check());
  options.ceres->prior_position_loss_scale = 1.0;

#ifdef COLMAP_CUNLS_ENABLED
  options.backend = BundleAdjustmentBackend::CUNLS;
  EXPECT_TRUE(options.Check());
  options.cunls->prior_position_loss_scale = 0.0;
  EXPECT_FALSE(options.Check());
#endif
}

TEST(BundleAdjustmentSummary, IsSolutionUsable) {
  BundleAdjustmentSummary summary;

  summary.termination_type = BundleAdjustmentTerminationType::CONVERGENCE;
  EXPECT_TRUE(summary.IsSolutionUsable());

  summary.termination_type = BundleAdjustmentTerminationType::NO_CONVERGENCE;
  EXPECT_TRUE(summary.IsSolutionUsable());

  summary.termination_type = BundleAdjustmentTerminationType::USER_SUCCESS;
  EXPECT_TRUE(summary.IsSolutionUsable());

  summary.termination_type = BundleAdjustmentTerminationType::FAILURE;
  EXPECT_FALSE(summary.IsSolutionUsable());

  summary.termination_type = BundleAdjustmentTerminationType::USER_FAILURE;
  EXPECT_FALSE(summary.IsSolutionUsable());
}

TEST(BundleAdjustmentConfig, NumResiduals) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 4;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 100;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const std::vector<image_t> image_ids = reconstruction.RegImageIds();
  CHECK_EQ(image_ids.size(), 4);

  BundleAdjustmentConfig config;

  config.AddImage(image_ids[0]);
  config.AddImage(image_ids[1]);
  EXPECT_EQ(config.NumResiduals(reconstruction), 400);

  config.AddVariablePoint(1);
  EXPECT_EQ(config.NumResiduals(reconstruction), 404);

  config.AddConstantPoint(2);
  EXPECT_EQ(config.NumResiduals(reconstruction), 408);

  config.AddImage(image_ids[2]);
  EXPECT_EQ(config.NumResiduals(reconstruction), 604);

  config.AddImage(image_ids[3]);
  EXPECT_EQ(config.NumResiduals(reconstruction), 800);

  config.IgnorePoint(3);
  EXPECT_EQ(config.NumResiduals(reconstruction), 792);
}

TEST(BundleAdjustmentConfig, AddRemoveImage) {
  BundleAdjustmentConfig config;
  EXPECT_EQ(config.NumImages(), 0);

  config.AddImage(1);
  config.AddImage(2);
  config.AddImage(3);
  EXPECT_EQ(config.NumImages(), 3);
  EXPECT_TRUE(config.HasImage(1));
  EXPECT_TRUE(config.HasImage(2));
  EXPECT_TRUE(config.HasImage(3));
  EXPECT_FALSE(config.HasImage(4));

  config.RemoveImage(2);
  EXPECT_EQ(config.NumImages(), 2);
  EXPECT_TRUE(config.HasImage(1));
  EXPECT_FALSE(config.HasImage(2));
  EXPECT_TRUE(config.HasImage(3));

  // Removing non-existent image is a no-op
  config.RemoveImage(99);
  EXPECT_EQ(config.NumImages(), 2);
}

TEST(BundleAdjustmentConfig, ConstantVariableCamIntrinsics) {
  BundleAdjustmentConfig config;
  EXPECT_EQ(config.NumConstantCamIntrinsics(), 0);

  config.SetConstantCamIntrinsics(1);
  config.SetConstantCamIntrinsics(2);
  EXPECT_EQ(config.NumConstantCamIntrinsics(), 2);
  EXPECT_TRUE(config.HasConstantCamIntrinsics(1));
  EXPECT_TRUE(config.HasConstantCamIntrinsics(2));
  EXPECT_FALSE(config.HasConstantCamIntrinsics(3));

  config.SetVariableCamIntrinsics(1);
  EXPECT_EQ(config.NumConstantCamIntrinsics(), 1);
  EXPECT_FALSE(config.HasConstantCamIntrinsics(1));
  EXPECT_TRUE(config.HasConstantCamIntrinsics(2));

  const auto& constant_cams = config.ConstantCamIntrinsics();
  EXPECT_EQ(constant_cams.size(), 1);
  EXPECT_EQ(constant_cams.count(2), 1);
}

TEST(BundleAdjustmentConfig, ConstantVariableSensorFromRigPose) {
  BundleAdjustmentConfig config;
  EXPECT_EQ(config.NumConstantSensorFromRigPoses(), 0);

  sensor_t sensor1(SensorType::CAMERA, 1);
  sensor_t sensor2(SensorType::CAMERA, 2);

  config.SetConstantSensorFromRigPose(sensor1);
  config.SetConstantSensorFromRigPose(sensor2);
  EXPECT_EQ(config.NumConstantSensorFromRigPoses(), 2);
  EXPECT_TRUE(config.HasConstantSensorFromRigPose(sensor1));
  EXPECT_TRUE(config.HasConstantSensorFromRigPose(sensor2));

  config.SetVariableSensorFromRigPose(sensor1);
  EXPECT_EQ(config.NumConstantSensorFromRigPoses(), 1);
  EXPECT_FALSE(config.HasConstantSensorFromRigPose(sensor1));
  EXPECT_TRUE(config.HasConstantSensorFromRigPose(sensor2));

  const auto& constant_poses = config.ConstantSensorFromRigPoses();
  EXPECT_EQ(constant_poses.size(), 1);
  EXPECT_EQ(constant_poses.count(sensor2), 1);
}

TEST(BundleAdjustmentConfig, ConstantVariableRigFromWorldPose) {
  BundleAdjustmentConfig config;
  EXPECT_EQ(config.NumConstantRigFromWorldPoses(), 0);

  config.SetConstantRigFromWorldPose(1);
  config.SetConstantRigFromWorldPose(2);
  EXPECT_EQ(config.NumConstantRigFromWorldPoses(), 2);
  EXPECT_TRUE(config.HasConstantRigFromWorldPose(1));
  EXPECT_TRUE(config.HasConstantRigFromWorldPose(2));

  config.SetVariableRigFromWorldPose(1);
  EXPECT_EQ(config.NumConstantRigFromWorldPoses(), 1);
  EXPECT_FALSE(config.HasConstantRigFromWorldPose(1));
  EXPECT_TRUE(config.HasConstantRigFromWorldPose(2));

  const auto& constant_rig_poses = config.ConstantRigFromWorldPoses();
  EXPECT_EQ(constant_rig_poses.size(), 1);
  EXPECT_EQ(constant_rig_poses.count(2), 1);
}

TEST(BundleAdjustmentConfig, ConstantVariablePoints) {
  BundleAdjustmentConfig config;
  EXPECT_EQ(config.NumPoints(), 0);
  EXPECT_EQ(config.NumVariablePoints(), 0);
  EXPECT_EQ(config.NumConstantPoints(), 0);

  config.AddVariablePoint(1);
  config.AddVariablePoint(2);
  EXPECT_EQ(config.NumPoints(), 2);
  EXPECT_EQ(config.NumVariablePoints(), 2);
  EXPECT_EQ(config.NumConstantPoints(), 0);
  EXPECT_TRUE(config.HasPoint(1));
  EXPECT_TRUE(config.HasVariablePoint(1));
  EXPECT_FALSE(config.HasConstantPoint(1));

  config.AddConstantPoint(3);
  EXPECT_EQ(config.NumPoints(), 3);
  EXPECT_EQ(config.NumVariablePoints(), 2);
  EXPECT_EQ(config.NumConstantPoints(), 1);
  EXPECT_TRUE(config.HasPoint(3));
  EXPECT_FALSE(config.HasVariablePoint(3));
  EXPECT_TRUE(config.HasConstantPoint(3));

  config.RemoveVariablePoint(1);
  EXPECT_EQ(config.NumVariablePoints(), 1);
  EXPECT_FALSE(config.HasPoint(1));

  config.RemoveConstantPoint(3);
  EXPECT_EQ(config.NumConstantPoints(), 0);
  EXPECT_FALSE(config.HasPoint(3));

  const auto& var_points = config.VariablePoints();
  EXPECT_EQ(var_points.size(), 1);
  EXPECT_EQ(var_points.count(2), 1);
  const auto& const_points = config.ConstantPoints();
  EXPECT_TRUE(const_points.empty());
}

TEST(BundleAdjustmentConfig, IgnoredPoints) {
  BundleAdjustmentConfig config;
  EXPECT_FALSE(config.IsIgnoredPoint(1));

  config.IgnorePoint(1);
  EXPECT_TRUE(config.IsIgnoredPoint(1));
  EXPECT_FALSE(config.IsIgnoredPoint(2));
}

TEST(BundleAdjustmentConfig, Images) {
  BundleAdjustmentConfig config;
  config.AddImage(5);
  config.AddImage(10);

  const auto& images = config.Images();
  EXPECT_EQ(images.size(), 2);
  EXPECT_EQ(images.count(5), 1);
  EXPECT_EQ(images.count(10), 1);
}

TEST(BundleAdjustmentSummary, BriefReport) {
  BundleAdjustmentSummary summary;
  summary.termination_type = BundleAdjustmentTerminationType::CONVERGENCE;
  summary.num_residuals = 42;

  const std::string report = summary.BriefReport();
  EXPECT_NE(report.find("CONVERGENCE"), std::string::npos);
  EXPECT_NE(report.find("42"), std::string::npos);
}

// Parameterized test for generic BundleAdjuster interface across backends.
class BundleAdjusterBackendTest
    : public ::testing::TestWithParam<BundleAdjustmentBackend> {
 protected:
  void SetUp() override {
#if defined(CASPAR_ENABLED) || defined(COLMAP_CUNLS_ENABLED)
    if ((GetParam() == BundleAdjustmentBackend::CASPAR ||
         GetParam() == BundleAdjustmentBackend::CUNLS) &&
        GetNumCudaDevices() == 0) {
      GTEST_SKIP() << "No CUDA devices available";
    }
#endif
  }
};

TEST_P(BundleAdjusterBackendTest, Nominal) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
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
  options.backend = GetParam();

  std::unique_ptr<BundleAdjuster> bundle_adjuster =
      CreateDefaultBundleAdjuster(options, config, reconstruction);

  // Test abstract interface accessors
  EXPECT_EQ(bundle_adjuster->Options().backend, GetParam());
  EXPECT_EQ(bundle_adjuster->Config().NumImages(), 10);

  // Solve and verify through abstract interface
  const auto summary = bundle_adjuster->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_GT(summary->num_residuals, 0);

  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
}

TEST_P(BundleAdjusterBackendTest, NominalMultiCameraRigConstantSensorFromRig) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 10;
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
  options.backend = GetParam();
  options.refine_sensor_from_rig = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());

  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.1,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
}

TEST_P(BundleAdjusterBackendTest, TwoView) {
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
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 400);

  ExpectVariableCamFromWorld(reconstruction.Image(1),
                             orig_reconstruction.Image(1));
  ExpectVariableCamFromWorld(reconstruction.Image(2),
                             orig_reconstruction.Image(2));
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST_P(BundleAdjusterBackendTest, TwoViewConstantCamera) {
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
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.SetConstantRigFromWorldPose(1);
  config.SetConstantRigFromWorldPose(2);
  config.SetConstantCamIntrinsics(1);

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 400);

  ExpectConstantCamera(reconstruction.Camera(1), orig_reconstruction.Camera(1));
  ExpectVariableCamera(reconstruction.Camera(2), orig_reconstruction.Camera(2));
  ExpectConstantCamFromWorld(reconstruction.Image(1),
                             orig_reconstruction.Image(1));
  ExpectConstantCamFromWorld(reconstruction.Image(2),
                             orig_reconstruction.Image(2));
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST_P(BundleAdjusterBackendTest, PartiallyContainedTracks) {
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
  reconstruction.DeleteObservation(3, 0);
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.SetConstantRigFromWorldPose(1);
  config.SetConstantRigFromWorldPose(2);

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 400);

  ExpectVariableCamera(reconstruction.Camera(1), orig_reconstruction.Camera(1));
  ExpectVariableCamera(reconstruction.Camera(2), orig_reconstruction.Camera(2));
  ExpectConstantCamera(reconstruction.Camera(3), orig_reconstruction.Camera(3));
  ExpectConstantCamFromWorld(reconstruction.Image(3),
                             orig_reconstruction.Image(3));
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    if (point3D_id == variable_point3D_id) {
      ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
    } else {
      ExpectConstantPoint(point3D, orig_reconstruction.Point3D(point3D_id));
    }
  }
}

TEST_P(BundleAdjusterBackendTest, MinimumTrackLength) {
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

  reconstruction.DeleteObservation(3, 0);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.min_track_length = 3;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());

  // 99 points x 3 observations x 2 residuals per observation. The point with
  // a two-observation track is excluded.
  EXPECT_EQ(2 * summary->num_reprojection_observations, 594);
}

TEST_P(BundleAdjusterBackendTest, MinimumTrackLengthWithExternalObservations) {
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

  // Shorten one track from three to two observations. The remaining
  // observations are split between a configured image and an external image.
  reconstruction.DeleteObservation(2, 0);

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  for (const auto& [point3D_id, _] : reconstruction.Points3D()) {
    config.AddVariablePoint(point3D_id);
  }

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.min_track_length = 3;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());

  // 99 points x 3 observations x 2 residuals per observation. The point with
  // a two-observation track is excluded from both configured and external
  // images.
  EXPECT_EQ(2 * summary->num_reprojection_observations, 594);
}

TEST_P(BundleAdjusterBackendTest, ConstantPoints) {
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
  const Reconstruction orig_reconstruction = reconstruction;

  const point3D_t constant_point3D_id1 = 1;
  const point3D_t constant_point3D_id2 = 2;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.AddConstantPoint(constant_point3D_id1);
  config.AddConstantPoint(constant_point3D_id2);

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 400);

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    if (point3D_id == constant_point3D_id1 ||
        point3D_id == constant_point3D_id2) {
      ExpectConstantPoint(point3D, orig_reconstruction.Point3D(point3D_id));
    } else {
      ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
    }
  }
}

TEST_P(BundleAdjusterBackendTest, ConstantPoints3D) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 20;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 1;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  const Reconstruction original_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.refine_points3D = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 80);

  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectConstantPoint(point3D, original_reconstruction.Point3D(point3D_id));
  }
}

TEST_P(BundleAdjusterBackendTest, VariableImage) {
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
  config.SetConstantRigFromWorldPose(1);

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 600);

  ExpectConstantCamFromWorld(reconstruction.Image(1),
                             orig_reconstruction.Image(1));
  ExpectVariableCamFromWorld(reconstruction.Image(2),
                             orig_reconstruction.Image(2));
  ExpectVariableCamFromWorld(reconstruction.Image(3),
                             orig_reconstruction.Image(3));
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST_P(BundleAdjusterBackendTest, ConstantRigFromWorld) {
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
  options.backend = GetParam();
  options.refine_rig_from_world = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 600);

  for (const image_t image_id : {1, 2, 3}) {
    ExpectConstantCamFromWorld(reconstruction.Image(image_id),
                               orig_reconstruction.Image(image_id));
  }
  for (const auto& [point3D_id, point3D] : reconstruction.Points3D()) {
    ExpectVariablePoint(point3D, orig_reconstruction.Point3D(point3D_id));
  }
}

TEST_P(BundleAdjusterBackendTest, ConstantFocalLengthAndExtraParams) {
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
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.refine_focal_length = false;
  options.refine_extra_params = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 400);

  const size_t focal_length_idx = SimpleRadialCameraModel::focal_length_idxs[0];
  const size_t extra_param_idx = SimpleRadialCameraModel::extra_params_idxs[0];
  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    const Camera& orig_camera = orig_reconstruction.Camera(camera_id);
    EXPECT_EQ(camera.params[focal_length_idx],
              orig_camera.params[focal_length_idx]);
    EXPECT_EQ(camera.params[extra_param_idx],
              orig_camera.params[extra_param_idx]);
  }
}

TEST_P(BundleAdjusterBackendTest, VariablePrincipalPoint) {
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
  const Reconstruction orig_reconstruction = reconstruction;

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.refine_principal_point = true;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(2 * summary->num_reprojection_observations, 400);

  const size_t principal_point_idx_x =
      SimpleRadialCameraModel::principal_point_idxs[0];
  const size_t principal_point_idx_y =
      SimpleRadialCameraModel::principal_point_idxs[1];
  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    const Camera& orig_camera = orig_reconstruction.Camera(camera_id);
    EXPECT_NE(camera.params[principal_point_idx_x],
              orig_camera.params[principal_point_idx_x]);
    EXPECT_NE(camera.params[principal_point_idx_y],
              orig_camera.params[principal_point_idx_y]);
  }
}

TEST_P(BundleAdjusterBackendTest, IgnorePoint) {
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

  BundleAdjustmentConfig config;
  config.AddImage(1);
  config.AddImage(2);
  config.IgnorePoint(42);

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());

  // 99 points (point 42 ignored), 2 images, 2 residuals per observation.
  EXPECT_EQ(2 * summary->num_reprojection_observations, 396);
}

TEST_P(BundleAdjusterBackendTest, SupportedCameraModels) {
  std::vector<CameraModelId> models;
  switch (GetParam()) {
    case BundleAdjustmentBackend::CERES:
    case BundleAdjustmentBackend::CUNLS:
      models = {CameraModelId::kSimplePinhole,
                CameraModelId::kPinhole,
                CameraModelId::kSimpleRadial,
                CameraModelId::kRadial,
                CameraModelId::kOpenCV,
                CameraModelId::kOpenCVFisheye,
                CameraModelId::kFullOpenCV,
                CameraModelId::kSimpleFisheye,
                CameraModelId::kFisheye,
                CameraModelId::kSimpleRadialFisheye,
                CameraModelId::kRadialFisheye,
                CameraModelId::kThinPrismFisheye,
                CameraModelId::kRadTanThinPrismFisheye,
                CameraModelId::kSimpleDivision,
                CameraModelId::kDivision,
                CameraModelId::kFOV,
                CameraModelId::kEUCM,
                CameraModelId::kSkewedPinhole,
                CameraModelId::kEquirectangular};
      break;
    case BundleAdjustmentBackend::CASPAR:
      models = {CameraModelId::kPinhole, CameraModelId::kSimpleRadial};
      break;
  }

  for (const CameraModelId model_id : models) {
    SCOPED_TRACE(CameraModelIdToName(model_id));
    Reconstruction gt_reconstruction;
    SyntheticDatasetOptions data;
    data.num_rigs = 1;
    data.num_cameras_per_rig = 1;
    data.num_frames_per_rig = 8;
    data.num_points3D = 150;
    data.camera_model_id = model_id;
    data.camera_params = CameraModelInitializeParams(
        model_id, /*focal_length=*/1280, /*width=*/1024, /*height=*/768);
    if (model_id == CameraModelId::kSimpleRadial ||
        model_id == CameraModelId::kRadial ||
        model_id == CameraModelId::kSimpleRadialFisheye ||
        model_id == CameraModelId::kRadialFisheye ||
        model_id == CameraModelId::kSimpleDivision) {
      data.camera_params[3] = -0.05;
    } else if (model_id == CameraModelId::kOpenCV ||
               model_id == CameraModelId::kFullOpenCV) {
      data.camera_params[4] = -0.05;
      data.camera_params[5] = 0.01;
      data.camera_params[6] = 0.001;
      data.camera_params[7] = -0.001;
    } else if (model_id == CameraModelId::kOpenCVFisheye ||
               model_id == CameraModelId::kThinPrismFisheye ||
               model_id == CameraModelId::kRadTanThinPrismFisheye) {
      data.camera_params[4] = -0.05;
      data.camera_params[5] = 0.01;
    } else if (model_id == CameraModelId::kEUCM) {
      data.camera_params[4] = 0.3;
      data.camera_params[5] = 1.1;
    } else if (model_id == CameraModelId::kDivision) {
      data.camera_params[4] = -0.05;
    } else if (model_id == CameraModelId::kFOV) {
      data.camera_params[4] = 0.5;
    } else if (model_id == CameraModelId::kSkewedPinhole) {
      data.camera_params[4] = 10.0;
    }
    SynthesizeDataset(data, &gt_reconstruction);

    Reconstruction reconstruction = gt_reconstruction;
    SyntheticNoiseOptions noise;
    noise.point2D_stddev = 0.25;
    noise.point3D_stddev = 0.02;
    noise.rig_from_world_rotation_stddev = 0.25;
    noise.rig_from_world_translation_stddev = 0.02;
    SynthesizeNoise(noise, &reconstruction);
    if (CameraModelIsPerspective(model_id)) {
      Camera& cam = reconstruction.Camera(1);
      for (const size_t f_idx : cam.FocalLengthIdxs()) {
        cam.params[f_idx] *= 1.02;
      }
    }

    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }

    BundleAdjustmentOptions options;
    options.backend = GetParam();
    options.print_summary = false;
    const auto summary =
        CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
    ASSERT_TRUE(summary->IsSolutionUsable());
    EXPECT_EQ(summary->num_reprojection_observations,
              reconstruction.ComputeNumObservations());
    EXPECT_THAT(gt_reconstruction,
                ReconstructionNear(reconstruction,
                                   /*max_rotation_error_deg=*/0.2,
                                   /*max_proj_center_error=*/0.2,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

TEST_P(BundleAdjusterBackendTest, MixedCameraModels) {
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions data;
  data.num_rigs = 3;
  data.num_cameras_per_rig = 1;
  data.num_frames_per_rig = 4;
  data.num_points3D = 150;
  data.camera_model_id = PinholeCameraModel::model_id;
  data.camera_params = {1280, 1280, 512, 384};
  SynthesizeDataset(data, &gt_reconstruction);

  // Convert camera 2 to SIMPLE_RADIAL and (for CERES/CUNLS) camera 3 to OPENCV,
  // re-projecting 2D observations so all models share the same 3D scene.
  auto convert_camera = [&](const camera_t camera_id,
                            const CameraModelId model_id,
                            const std::vector<double>& params) {
    Camera& cam = gt_reconstruction.Camera(camera_id);
    cam.model_id = model_id;
    cam.params = params;
    for (const image_t image_id : gt_reconstruction.RegImageIds()) {
      Image& img = gt_reconstruction.Image(image_id);
      if (img.CameraId() != camera_id) {
        continue;
      }
      for (point2D_t idx = 0; idx < img.NumPoints2D(); ++idx) {
        Point2D& pt2d = img.Point2D(idx);
        if (!pt2d.HasPoint3D()) {
          continue;
        }
        const auto proj =
            cam.ImgFromCam(img.CamFromWorld() *
                           gt_reconstruction.Point3D(pt2d.point3D_id).xyz);
        ASSERT_TRUE(proj.has_value());
        pt2d.xy = *proj;
      }
    }
  };
  convert_camera(2, CameraModelId::kSimpleRadial, {1280, 512, 384, -0.05});
  if (GetParam() != BundleAdjustmentBackend::CASPAR) {
    convert_camera(3,
                   CameraModelId::kOpenCV,
                   {1280, 1280, 512, 384, -0.05, 0.01, 0.001, -0.001});
  }

  Reconstruction reconstruction = gt_reconstruction;
  SyntheticNoiseOptions noise;
  noise.point2D_stddev = 0.25;
  noise.point3D_stddev = 0.02;
  noise.rig_from_world_rotation_stddev = 0.25;
  noise.rig_from_world_translation_stddev = 0.02;
  SynthesizeNoise(noise, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.print_summary = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(summary->num_reprojection_observations,
            reconstruction.ComputeNumObservations());
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.2,
                                 /*max_proj_center_error=*/0.2,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
}

TEST_P(BundleAdjusterBackendTest, CameraParameterBounds) {
  if (GetParam() == BundleAdjustmentBackend::CASPAR) {
    GTEST_SKIP() << "Caspar does not support camera parameter bounds";
  }

  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions data;
  data.num_rigs = 1;
  data.num_cameras_per_rig = 1;
  data.num_frames_per_rig = 8;
  data.num_points3D = 150;
  data.camera_model_id = SimpleRadialCameraModel::model_id;
  data.camera_params = {1280, 512, 384, 0.25};
  SynthesizeDataset(data, &gt_reconstruction);

  Reconstruction reconstruction = gt_reconstruction;
  SyntheticNoiseOptions noise;
  noise.point2D_stddev = 0.2;
  noise.point3D_stddev = 0.01;
  SynthesizeNoise(noise, &reconstruction);
  // Start outside the upper bound (0.1) so the test verifies both initial
  // clamping and convergence onto the active upper wall (GT k1 = 0.25).
  reconstruction.Camera(1).params[3] = 0.15;

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.print_summary = false;
  options.camera_prior.extra_params_weight = 0.0;
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  options.camera_bounds.max_extra_param = 0.1;

  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  const Camera& cam = reconstruction.Camera(1);
  const CameraParamBounds bounds =
      cam.ParamsBounds(options.camera_bounds.min_focal_length_ratio,
                       options.camera_bounds.max_focal_length_ratio,
                       options.camera_bounds.max_extra_param);
  EXPECT_GE(cam.params[0], bounds.lower[0]);
  EXPECT_LE(cam.params[0], bounds.upper[0]);
  EXPECT_GE(cam.params[3], bounds.lower[3]);
  EXPECT_LE(cam.params[3], bounds.upper[3]);
  // GT k1 is 0.25, so the solver should drive k1 near the active 0.1 wall.
  EXPECT_GT(cam.params[3], 0.08);
}

TEST_P(BundleAdjusterBackendTest, RobustLossFunctions) {
  if (GetParam() == BundleAdjustmentBackend::CASPAR) {
    GTEST_SKIP() << "Caspar does not support robust loss functions";
  }

  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions data;
  data.num_rigs = 1;
  data.num_cameras_per_rig = 1;
  data.num_frames_per_rig = 8;
  data.num_points3D = 150;
  data.camera_model_id = SimpleRadialCameraModel::model_id;
  data.camera_params = {1280, 512, 384, -0.05};
  SynthesizeDataset(data, &gt_reconstruction);

  Reconstruction noisy_reconstruction = gt_reconstruction;
  SyntheticNoiseOptions noise;
  noise.point2D_stddev = 0.2;
  noise.point3D_stddev = 0.02;
  noise.rig_from_world_rotation_stddev = 0.25;
  noise.rig_from_world_translation_stddev = 0.02;
  SynthesizeNoise(noise, &noisy_reconstruction);

  // Corrupt ~5% of 2D observations with 80 px outliers.
  int obs_counter = 0;
  for (const image_t image_id : noisy_reconstruction.RegImageIds()) {
    Image& image = noisy_reconstruction.Image(image_id);
    for (point2D_t idx = 0; idx < image.NumPoints2D(); ++idx) {
      Point2D& pt2d = image.Point2D(idx);
      if (!pt2d.HasPoint3D()) {
        continue;
      }
      if (++obs_counter % 20 == 0) {
        pt2d.xy += Eigen::Vector2d(80.0, -80.0);
      }
    }
  }

  for (const CeresLossFunctionType loss_type :
       {CeresLossFunctionType::SOFT_L1,
        CeresLossFunctionType::CAUCHY,
        CeresLossFunctionType::HUBER,
        CeresLossFunctionType::GEMAN_MCCLURE}) {
    SCOPED_TRACE(CeresLossFunctionTypeToString(loss_type));
    Reconstruction reconstruction = noisy_reconstruction;
    BundleAdjustmentConfig config;
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }
    BundleAdjustmentOptions options;
    options.backend = GetParam();
    options.print_summary = false;
    if (GetParam() == BundleAdjustmentBackend::CERES) {
      options.ceres->loss_function_type = loss_type;
      options.ceres->loss_function_scale = 2.0;
      options.ceres->loss_function_weight = 2.0;
    } else if (GetParam() == BundleAdjustmentBackend::CUNLS) {
      options.cunls->loss_function_type = loss_type;
      options.cunls->loss_function_scale = 2.0;
      options.cunls->loss_function_weight = 2.0;
    }
    const auto summary =
        CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
    ASSERT_TRUE(summary->IsSolutionUsable());
    EXPECT_THAT(gt_reconstruction,
                ReconstructionNear(reconstruction,
                                   /*max_rotation_error_deg=*/0.25,
                                   /*max_proj_center_error=*/0.25,
                                   /*max_scale_error=*/std::nullopt,
                                   /*num_obs_tolerance=*/0.0));
  }
}

TEST_P(BundleAdjusterBackendTest, NominalMultiCameraRig) {
  if (GetParam() == BundleAdjustmentBackend::CASPAR) {
    GTEST_SKIP() << "Caspar does not support variable sensor_from_rig";
  }

  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 3;
  synthetic_dataset_options.num_frames_per_rig = 8;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);

  Reconstruction reconstruction = gt_reconstruction;
  SyntheticNoiseOptions synthetic_noise_options;
  synthetic_noise_options.point2D_stddev = 0.25;
  synthetic_noise_options.point3D_stddev = 0.02;
  synthetic_noise_options.rig_from_world_rotation_stddev = 0.5;
  synthetic_noise_options.rig_from_world_translation_stddev = 0.05;
  SynthesizeNoise(synthetic_noise_options, &reconstruction);
  for (const auto& [rig_id, _] : reconstruction.Rigs()) {
    Rig& rig = reconstruction.Rig(rig_id);
    for (auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
      sensor_from_rig->rotation() =
          Eigen::AngleAxisd(0.03, Eigen::Vector3d(1, -1, 1).normalized()) *
          sensor_from_rig->rotation();
      sensor_from_rig->translation() += Eigen::Vector3d(0.03, -0.02, 0.01);
    }
  }

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.refine_sensor_from_rig = true;
  options.print_summary = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(summary->num_reprojection_observations,
            reconstruction.ComputeNumObservations());
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.2,
                                 /*max_proj_center_error=*/0.2,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.0));
}

TEST_P(BundleAdjusterBackendTest, PositionPriors) {
  if (GetParam() == BundleAdjustmentBackend::CASPAR) {
    GTEST_SKIP() << "Caspar does not support camera position priors";
  }

  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions data;
  data.num_rigs = 1;
  data.num_cameras_per_rig = 2;
  data.num_frames_per_rig = 8;
  data.num_points3D = 150;
  SynthesizeDataset(data, &gt_reconstruction);

  // Shift ground truth to large metric-like coordinates and collect priors.
  gt_reconstruction.Transform(Sim3d(
      2.5, Eigen::Quaterniond::Identity(), Eigen::Vector3d(500, -300, 100)));

  BundleAdjustmentConfig config;
  BundleAdjustmentPriors priors;
  for (const image_t image_id : gt_reconstruction.RegImageIds()) {
    config.AddImage(image_id);
    const Image& image = gt_reconstruction.Image(image_id);
    PosePrior prior;
    prior.corr_data_id = image.DataId();
    prior.position = image.ProjectionCenter();
    prior.position_covariance = Eigen::Matrix3d::Identity() * 1e-4;
    prior.coordinate_system = PosePrior::CoordinateSystem::CARTESIAN;
    priors.pose_priors.push_back(prior);
  }
  // Corrupt one prior with a large 10 m outlier to verify robust loss handling.
  priors.pose_priors[0].position += Eigen::Vector3d(10.0, -10.0, 5.0);

  Reconstruction reconstruction = gt_reconstruction;
  // Apply an arbitrary similarity transform + noise before BA.
  reconstruction.Transform(Sim3d(
      0.3,
      Eigen::Quaterniond(Eigen::AngleAxisd(0.4, Eigen::Vector3d::UnitZ())),
      Eigen::Vector3d(-12.0, 7.0, 3.0)));
  SyntheticNoiseOptions noise;
  noise.point2D_stddev = 0.2;
  noise.point3D_stddev = 0.01;
  noise.rig_from_world_rotation_stddev = 0.2;
  noise.rig_from_world_translation_stddev = 0.01;
  SynthesizeNoise(noise, &reconstruction);
  for (const auto& [rig_id, _] : reconstruction.Rigs()) {
    Rig& rig = reconstruction.Rig(rig_id);
    for (auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
      sensor_from_rig->rotation() =
          Eigen::AngleAxisd(0.02, Eigen::Vector3d(0, 1, 1).normalized()) *
          sensor_from_rig->rotation();
      sensor_from_rig->translation() += Eigen::Vector3d(0.02, -0.01, 0.01);
    }
  }

  BundleAdjustmentOptions options;
  options.backend = GetParam();
  options.refine_sensor_from_rig = true;
  options.pose_prior.use_position = true;
  options.pose_prior.position_alignment_ransac.random_seed = 0;
  options.print_summary = false;
  if (GetParam() == BundleAdjustmentBackend::CERES) {
    options.ceres->solver_options.max_num_iterations = 200;
    options.ceres->prior_position_loss_function_type =
        CeresLossFunctionType::CAUCHY;
    options.ceres->prior_position_loss_scale = 1.0;
  } else if (GetParam() == BundleAdjustmentBackend::CUNLS) {
    options.cunls->prior_position_loss_function_type =
        CeresLossFunctionType::CAUCHY;
    options.cunls->prior_position_loss_scale = 1.0;
  }

  const auto adjuster =
      CreateDefaultBundleAdjuster(options, config, reconstruction, priors);
  EXPECT_TRUE(adjuster->NormalizedFromMetric().has_value());
  const auto summary = adjuster->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_TRUE(reconstruction.HasMetricScale());
  EXPECT_THAT(gt_reconstruction,
              ReconstructionNear(reconstruction,
                                 /*max_rotation_error_deg=*/0.2,
                                 /*max_proj_center_error=*/0.2,
                                 /*max_scale_error=*/0.02,
                                 /*num_obs_tolerance=*/0.0,
                                 /*align=*/false));
}

INSTANTIATE_TEST_SUITE_P(BundleAdjusterBackends,
                         BundleAdjusterBackendTest,
                         ::testing::ValuesIn(BundleAdjustmentBackends()));

TEST(BundleAdjustmentOptions, BoundsCheck) {
  BundleAdjustmentOptions options;
  EXPECT_TRUE(options.Check());

  options.camera_bounds.min_focal_length_ratio =
      std::numeric_limits<double>::infinity();
  EXPECT_FALSE(options.Check());
  options.camera_bounds.min_focal_length_ratio = 0.1;

  options.camera_bounds.max_focal_length_ratio = 0.05;
  EXPECT_FALSE(options.Check());
  options.camera_bounds.max_focal_length_ratio = 10.0;

  options.camera_bounds.max_extra_param =
      std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(options.Check());
  options.camera_bounds.max_extra_param = 1.0;

  // AUTO enables bounds only for EUCM; ON enables for all perspective models.
  EXPECT_FALSE(ShouldBoundCameraParams(CameraParamBoundsMode::OFF,
                                       EUCMCameraModel::model_id));
  EXPECT_FALSE(ShouldBoundCameraParams(CameraParamBoundsMode::AUTO,
                                       SimpleRadialCameraModel::model_id));
  EXPECT_TRUE(ShouldBoundCameraParams(CameraParamBoundsMode::AUTO,
                                      EUCMCameraModel::model_id));
  EXPECT_TRUE(ShouldBoundCameraParams(CameraParamBoundsMode::ON,
                                      SimpleRadialCameraModel::model_id));
  EXPECT_FALSE(ShouldBoundCameraParams(CameraParamBoundsMode::ON,
                                       EquirectangularCameraModel::model_id));

  options.backend = BundleAdjustmentBackend::CASPAR;
#ifdef CASPAR_ENABLED
  options.camera_bounds.mode = CameraParamBoundsMode::OFF;
  EXPECT_TRUE(options.Check());
  options.camera_bounds.mode = CameraParamBoundsMode::AUTO;
  EXPECT_TRUE(options.Check());
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  EXPECT_FALSE(options.Check());
#else
  options.camera_bounds.mode = CameraParamBoundsMode::OFF;
  EXPECT_FALSE(options.Check());
#endif
  options.camera_bounds.mode = CameraParamBoundsMode::OFF;
  options.backend = BundleAdjustmentBackend::CERES;

  options.camera_prior.extra_params_weight = -1.0;
  EXPECT_FALSE(options.Check());
  options.camera_prior.extra_params_weight =
      std::numeric_limits<double>::infinity();
  EXPECT_FALSE(options.Check());
  options.camera_prior.extra_params_weight = 5.0;
  EXPECT_TRUE(options.Check());

  // Caspar accepts default camera_prior.extra_params_weight (warns and ignores
  // it) when built with CASPAR_ENABLED.
  options.backend = BundleAdjustmentBackend::CASPAR;
#ifdef CASPAR_ENABLED
  EXPECT_TRUE(options.Check());
#else
  EXPECT_FALSE(options.Check());
#endif

  options.backend = BundleAdjustmentBackend::CUNLS;
#ifdef COLMAP_CUNLS_ENABLED
  options.camera_bounds.mode = CameraParamBoundsMode::OFF;
  EXPECT_TRUE(options.Check());
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  EXPECT_TRUE(options.Check());
#else
  EXPECT_FALSE(options.Check());
  Reconstruction empty_reconstruction;
  BundleAdjustmentConfig empty_config;
  EXPECT_THROW(
      CreateDefaultBundleAdjuster(options, empty_config, empty_reconstruction),
      std::invalid_argument);
#endif
}

TEST(CuNLSBundleAdjustmentOptions, CheckValidationAndDefaults) {
  CuNLSBundleAdjustmentOptions options;
  EXPECT_TRUE(options.Check());
  EXPECT_DOUBLE_EQ(options.prior_position_loss_scale,
                   std::sqrt(kChiSquare95ThreeDof));

  options.max_num_iterations = 0;
  EXPECT_FALSE(options.Check());
  options.max_num_iterations = 50;

  options.prior_position_loss_scale = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(options.Check());
  options.prior_position_loss_scale = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(options.Check());
  options.prior_position_loss_scale = 0.0;
  EXPECT_FALSE(options.Check());
  options.prior_position_loss_scale = std::sqrt(kChiSquare95ThreeDof);

  options.loss_function_type = CeresLossFunctionType::CAUCHY;
  options.loss_function_scale = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(options.Check());
  options.loss_function_scale = 1.0;
  EXPECT_TRUE(options.Check());

  EXPECT_TRUE(
      IsBundleAdjustmentBackendAvailable(BundleAdjustmentBackend::CERES));
#ifdef COLMAP_CUNLS_ENABLED
  EXPECT_TRUE(
      IsBundleAdjustmentBackendAvailable(BundleAdjustmentBackend::CUNLS));
#else
  EXPECT_FALSE(
      IsBundleAdjustmentBackendAvailable(BundleAdjustmentBackend::CUNLS));
#endif
}

}  // namespace
}  // namespace colmap
