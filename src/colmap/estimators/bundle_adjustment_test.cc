// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment.h"

#include "colmap/estimators/bundle_adjustment_ceres.h"
#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/models.h"

#ifdef CASPAR_ENABLED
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
  return backends;
}

TEST(BundleAdjustmentOptions, Copy) {
  BundleAdjustmentOptions options;
  options.refine_focal_length = false;
  options.refine_principal_point = true;
  options.min_track_length = 5;
  options.focal_length_prior_weight = 1.5;
  options.principal_point_prior_weight = 2.5;
  options.extra_params_prior_weight = 3.5;
  options.bound_camera_params = true;
  options.min_focal_length_ratio = 0.2;
  options.max_focal_length_ratio = 5.0;
  options.max_extra_param = 0.5;
  options.ceres->solver_options.max_num_iterations = 42;

  BundleAdjustmentOptions copy = options;

  // Verify fields are copied
  EXPECT_EQ(copy.refine_focal_length, false);
  EXPECT_EQ(copy.refine_principal_point, true);
  EXPECT_EQ(copy.min_track_length, 5);
  EXPECT_EQ(copy.focal_length_prior_weight, 1.5);
  EXPECT_EQ(copy.principal_point_prior_weight, 2.5);
  EXPECT_EQ(copy.extra_params_prior_weight, 3.5);
  EXPECT_EQ(copy.bound_camera_params, true);
  EXPECT_EQ(copy.min_focal_length_ratio, 0.2);
  EXPECT_EQ(copy.max_focal_length_ratio, 5.0);
  EXPECT_EQ(copy.max_extra_param, 0.5);
  EXPECT_EQ(copy.ceres->solver_options.max_num_iterations, 42);

  // Verify deep copy of shared_ptr (different pointer instances)
  EXPECT_NE(options.ceres.get(), copy.ceres.get());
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
#ifdef CASPAR_ENABLED
    if (GetParam() == BundleAdjustmentBackend::CASPAR &&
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
  EXPECT_EQ(summary->num_residuals, 400);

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
  EXPECT_EQ(summary->num_residuals, 400);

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
  EXPECT_EQ(summary->num_residuals, 400);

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
  EXPECT_EQ(summary->num_residuals, 594);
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
  EXPECT_EQ(summary->num_residuals, 594);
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
  EXPECT_EQ(summary->num_residuals, 400);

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
  EXPECT_EQ(summary->num_residuals, 80);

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
  EXPECT_EQ(summary->num_residuals, 600);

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
  EXPECT_EQ(summary->num_residuals, 600);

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
  EXPECT_EQ(summary->num_residuals, 400);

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
  EXPECT_EQ(summary->num_residuals, 400);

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
  EXPECT_EQ(summary->num_residuals, 396);
}

INSTANTIATE_TEST_SUITE_P(BundleAdjusterBackends,
                         BundleAdjusterBackendTest,
                         ::testing::ValuesIn(BundleAdjustmentBackends()));

BundleAdjustmentConfig SynthesizeCameraBoundsDataset(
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

TEST(DefaultBundleAdjuster, BoundCameraParams) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeCameraBoundsDataset(&reconstruction);

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_principal_point = true;
  options.bound_camera_params = true;

  // Start from parameters that violate every bound; BA must clamp them first
  // and keep the solution non-bogus.
  camera.SetFocalLength(100 * std::max(camera.width, camera.height));
  camera.SetPrincipalPointX(-100);
  camera.params[camera.ExtraParamsIdxs()[0]] = 10 * options.max_extra_param;

  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_FALSE(camera.HasBogusParams(options.min_focal_length_ratio,
                                     options.max_focal_length_ratio,
                                     options.max_extra_param));
}

TEST(DefaultBundleAdjuster, BoundCameraParamsDegenerateIntervalPinsParam) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config =
      SynthesizeCameraBoundsDataset(&reconstruction);

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  // Perturb focal length and extra param, then collapse extra param bounds to
  // [0, 0] and focal bounds to [1.0 * max_dim, 1.0 * max_dim].
  camera.SetFocalLength(1.5 * camera.FocalLength());
  camera.params[camera.ExtraParamsIdxs()[0]] = 0.3;

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.bound_camera_params = true;
  options.min_focal_length_ratio = 1.0;
  options.max_focal_length_ratio = 1.0;
  options.max_extra_param = 0.0;

  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_DOUBLE_EQ(camera.FocalLength(),
                   static_cast<double>(std::max(camera.width, camera.height)));
  EXPECT_DOUBLE_EQ(camera.params[camera.ExtraParamsIdxs()[0]], 0.0);
}

TEST(DefaultBundleAdjuster, BoundCameraParamsEUCM) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config = SynthesizeCameraBoundsDataset(
      &reconstruction, EUCMCameraModel::model_id, {1280, 1280, 512, 384, 0, 1});

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  camera.params[camera.ExtraParamsIdxs()[0]] = -0.5;
  camera.params[camera.ExtraParamsIdxs()[1]] = -0.5;

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_principal_point = true;
  options.bound_camera_params = true;

  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_FALSE(camera.HasBogusParams(options.min_focal_length_ratio,
                                     options.max_focal_length_ratio,
                                     options.max_extra_param));
}

double SolveWithPerturbedFocalLength(CameraSource camera_source,
                                     double focal_length_prior_weight,
                                     double focal_length_scale) {
  SetPRNGSeed(0);
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 10;
  synthetic_dataset_options.num_points3D = 200;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  config.SetConstantRigFromWorldPose(1);
  config.SetConstantRigFromWorldPose(2);

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  camera.source = camera_source;
  camera.SetFocalLength(focal_length_scale * camera.FocalLength());

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_extra_params = false;
  options.focal_length_prior_weight = focal_length_prior_weight;

  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  return camera.FocalLength();
}

TEST(DefaultBundleAdjuster, FocalLengthPrior) {
  constexpr double kGtFocalLength = 1280;
  constexpr double kFocalLengthScale = 1.2;

  // Without a prior, the focal length converges back to ground truth.
  EXPECT_NEAR(
      SolveWithPerturbedFocalLength(CameraSource::EXIF, 0, kFocalLengthScale),
      kGtFocalLength,
      1);

  // With a strong prior, the focal length stays near its initial value.
  EXPECT_NEAR(
      SolveWithPerturbedFocalLength(CameraSource::EXIF, 1e6, kFocalLengthScale),
      kFocalLengthScale * kGtFocalLength,
      1);

  // Without a prior focal length source, the prior is ignored.
  EXPECT_NEAR(SolveWithPerturbedFocalLength(
                  CameraSource::GUESS, 1e6, kFocalLengthScale),
              kGtFocalLength,
              1);
}

TEST(DefaultBundleAdjuster, EUCMPriorsAndBounds) {
  Reconstruction reconstruction;
  const BundleAdjustmentConfig config = SynthesizeCameraBoundsDataset(
      &reconstruction, EUCMCameraModel::model_id, {1280, 1280, 512, 384, 0, 1});

  Camera& camera =
      reconstruction.Camera(reconstruction.Cameras().begin()->first);
  const size_t beta_idx = camera.ExtraParamsIdxs()[1];
  camera.params[beta_idx] = 0.4;

  BundleAdjustmentOptions options;
  options.print_summary = false;
  options.refine_principal_point = true;
  options.bound_camera_params = true;
  options.extra_params_prior_weight = 1e3;

  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  EXPECT_TRUE(summary->IsSolutionUsable());
  EXPECT_NEAR(camera.params[beta_idx], 1.0, 0.1);
  EXPECT_FALSE(camera.HasBogusParams(options.min_focal_length_ratio,
                                     options.max_focal_length_ratio,
                                     options.max_extra_param));
}

}  // namespace
}  // namespace colmap
