// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/bundle_adjustment_cunls.h"

#include "colmap/geometry/sim3.h"
#include "colmap/scene/projection.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/models.h"
#include "colmap/util/cuda.h"

#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

namespace colmap {
namespace {

// Evaluate both backends using the same double-precision COLMAP projection.
double ReprojectionRMSE(const Reconstruction& reconstruction) {
  double squared_error = 0.0;
  for (const auto& [_, point] : reconstruction.Points3D()) {
    for (const auto& el : point.track.Elements()) {
      const Image& image = reconstruction.Image(el.image_id);
      squared_error +=
          CalculateSquaredReprojectionError(image.Point2D(el.point2D_idx).xy,
                                            point.xyz,
                                            image.CamFromWorld(),
                                            *image.CameraPtr());
    }
  }
  return std::sqrt(squared_error / reconstruction.ComputeNumObservations());
}

TEST(CuNLSBundleAdjuster, RejectsUnsupportedOptions) {
  BundleAdjustmentOptions options;
  options.backend = BundleAdjustmentBackend::CUNLS;
  ASSERT_TRUE(options.Check());
  options.cunls->max_num_iterations = 0;
  EXPECT_FALSE(options.Check());
  options.cunls->max_num_iterations = 50;
  options.cunls->gpu_index = "-1";
  EXPECT_TRUE(options.Check());
  options.cunls->gpu_index = "-2";
  EXPECT_FALSE(options.Check());
  options.cunls->gpu_index = "";
  EXPECT_FALSE(options.Check());
  options.cunls->gpu_index = "0";
  EXPECT_TRUE(options.Check());
  options.pose_prior.use_position = true;
  EXPECT_FALSE(options.Check());
  options.pose_prior.use_position = false;
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  EXPECT_FALSE(options.Check());
}

TEST(CuNLSBundleAdjuster, RejectsUnsupportedCamera) {
  SyntheticDatasetOptions data;
  data.num_rigs = 1;
  data.camera_model_id = PinholeCameraModel::model_id;
  data.camera_params = {1280, 1280, 512, 384};
  Reconstruction reconstruction;
  SynthesizeDataset(data, &reconstruction);
  BundleAdjustmentOptions options;
  options.backend = BundleAdjustmentBackend::CUNLS;
  BundleAdjustmentConfig config;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    config.AddImage(image_id);
  }
  EXPECT_THROW(
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve(),
      std::invalid_argument);
}

class CuNLSBundleAdjusterTest : public testing::Test {
 protected:
  void SetUp() override {
    if (GetNumCudaDevices() == 0) {
      GTEST_SKIP() << "No CUDA devices available";
    }
    SyntheticDatasetOptions data;
    data.num_rigs = 1;
    data.num_frames_per_rig = 8;
    data.camera_model_id = SimpleRadialCameraModel::model_id;
    SynthesizeDataset(data, &reconstruction);
    SyntheticNoiseOptions noise;
    noise.point2D_stddev = 0.2;
    noise.point3D_stddev = 0.01;
    noise.rig_from_world_translation_stddev = 0.01;
    SynthesizeNoise(noise, &reconstruction);
    for (const image_t image_id : reconstruction.RegImageIds()) {
      config.AddImage(image_id);
    }
    options.backend = BundleAdjustmentBackend::CUNLS;
    options.print_summary = false;
  }

  void ExpectUnchanged(const Reconstruction& original) const {
    for (const auto& [id, camera] : original.Cameras()) {
      EXPECT_EQ(reconstruction.Camera(id).params, camera.params);
    }
    for (const auto& [id, frame] : original.Frames()) {
      EXPECT_EQ(reconstruction.Frame(id).RigFromWorld().params,
                frame.RigFromWorld().params);
    }
    for (const auto& [id, point] : original.Points3D()) {
      EXPECT_EQ(reconstruction.Point3D(id).xyz, point.xyz);
    }
  }

  Reconstruction reconstruction;
  BundleAdjustmentOptions options;
  BundleAdjustmentConfig config;
};

TEST_F(CuNLSBundleAdjusterTest, SharedCameraMatchesCeres) {
  Camera& camera = reconstruction.Camera(1);
  camera.SetFocalLength(1.03 * camera.FocalLength());
  camera.params[3] = 0.02;
  Reconstruction reference = reconstruction;
  BundleAdjustmentOptions ceres_options = options;
  ceres_options.backend = BundleAdjustmentBackend::CERES;
  const auto ceres_summary =
      CreateDefaultBundleAdjuster(ceres_options, config, reference)->Solve();
  ASSERT_TRUE(ceres_summary->IsSolutionUsable());

  const double initial_error = ReprojectionRMSE(reconstruction);
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_EQ(summary->num_residuals, ceres_summary->num_residuals);
  EXPECT_EQ(summary->num_reprojection_observations,
            reconstruction.ComputeNumObservations());
  const double final_error = ReprojectionRMSE(reconstruction);
  EXPECT_TRUE(std::isfinite(final_error));
  EXPECT_LT(final_error, initial_error);
  EXPECT_NEAR(final_error, ReprojectionRMSE(reference), 1e-3);
  EXPECT_NEAR(reconstruction.Camera(1).FocalLength(),
              reference.Camera(1).FocalLength(),
              1.0);
  EXPECT_NEAR(
      reconstruction.Camera(1).params[3], reference.Camera(1).params[3], 1e-3);
}

TEST_F(CuNLSBundleAdjusterTest, PreservesFixedAndIgnoredParameters) {
  const Reconstruction original = reconstruction;
  config.SetConstantCamIntrinsics(1);
  config.SetConstantRigFromWorldPose(1);
  config.AddConstantPoint(1);
  config.IgnorePoint(2);
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  // The observation of the fixed point in the fixed pose is also constant.
  EXPECT_EQ(summary->num_reprojection_observations,
            config.NumResiduals(original) / 2 - 1);
  EXPECT_EQ(reconstruction.Camera(1).params, original.Camera(1).params);
  EXPECT_EQ(reconstruction.Frame(1).RigFromWorld().params,
            original.Frame(1).RigFromWorld().params);
  EXPECT_EQ(reconstruction.Point3D(1).xyz, original.Point3D(1).xyz);
  EXPECT_EQ(reconstruction.Point3D(2).xyz, original.Point3D(2).xyz);
  EXPECT_LT(ReprojectionRMSE(reconstruction), ReprojectionRMSE(original));
}

TEST_F(CuNLSBundleAdjusterTest, PreservesCeresAccuracyAtConvergence) {
  // Without the distortion prior, RMSE and the accepted objective agree.
  options.camera_prior.extra_params_weight = 0;
  options.backend = BundleAdjustmentBackend::CERES;
  const auto reference =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_EQ(reference->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  const double initial_error = ReprojectionRMSE(reconstruction);
  options.backend = BundleAdjustmentBackend::CUNLS;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_LE(ReprojectionRMSE(reconstruction), initial_error);

  // Hitting max_num_iterations at a converged state must not throw.
  options.cunls->max_num_iterations = 1;
  const auto capped =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(capped->IsSolutionUsable());
  EXPECT_LE(ReprojectionRMSE(reconstruction), initial_error);
}

TEST_F(CuNLSBundleAdjusterTest, RejectsForeignCamera) {
  const Reconstruction original = reconstruction;
  Camera foreign = reconstruction.Camera(1);
  reconstruction.Image(1).SetCameraPtr(&foreign);
  EXPECT_THROW(
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve(),
      std::invalid_argument);
  reconstruction.Image(1).SetCameraPtr(&reconstruction.Camera(1));
  EXPECT_EQ(foreign.params, original.Camera(1).params);
  ExpectUnchanged(original);
}

TEST_F(CuNLSBundleAdjusterTest, RejectsNegativeDepth) {
  reconstruction.Point3D(1).xyz =
      Inverse(reconstruction.Image(1).CamFromWorld()) *
      Eigen::Vector3d(0, 0, -1);
  const Reconstruction original = reconstruction;
  EXPECT_THROW(
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve(),
      std::invalid_argument);
  ExpectUnchanged(original);
}

TEST_F(CuNLSBundleAdjusterTest, PointsOnly) {
  const Reconstruction original = reconstruction;
  config.SetConstantCamIntrinsics(1);
  options.refine_rig_from_world = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_LT(ReprojectionRMSE(reconstruction), ReprojectionRMSE(original));
  EXPECT_EQ(reconstruction.Camera(1).params, original.Camera(1).params);
  for (const auto& [id, frame] : original.Frames()) {
    EXPECT_EQ(reconstruction.Frame(id).RigFromWorld().params,
              frame.RigFromWorld().params);
  }
}

TEST_F(CuNLSBundleAdjusterTest, PosesOnly) {
  const Reconstruction original = reconstruction;
  config.SetConstantCamIntrinsics(1);
  options.refine_points3D = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_LT(ReprojectionRMSE(reconstruction), ReprojectionRMSE(original));
  EXPECT_EQ(reconstruction.Camera(1).params, original.Camera(1).params);
  for (const auto& [id, point] : original.Points3D()) {
    EXPECT_EQ(reconstruction.Point3D(id).xyz, point.xyz);
  }
}

TEST_F(CuNLSBundleAdjusterTest, ConstantRotationRefinesTranslationOnly) {
  const Reconstruction original = reconstruction;
  config.SetConstantCamIntrinsics(1);
  options.refine_points3D = false;
  options.constant_rig_from_world_rotation = true;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_LT(ReprojectionRMSE(reconstruction), ReprojectionRMSE(original));
  bool any_translation_moved = false;
  for (const auto& [id, frame] : original.Frames()) {
    const Rigid3d& updated = reconstruction.Frame(id).RigFromWorld();
    EXPECT_EQ(updated.rotation().coeffs(),
              frame.RigFromWorld().rotation().coeffs());
    if (updated.translation() != frame.RigFromWorld().translation()) {
      any_translation_moved = true;
    }
  }
  EXPECT_TRUE(any_translation_moved);
}

TEST_F(CuNLSBundleAdjusterTest, IndependentIntrinsicMasksAndMultipleCameras) {
  SyntheticDatasetOptions data;
  data.num_rigs = 2;
  data.num_cameras_per_rig = 1;
  data.num_frames_per_rig = 5;
  data.camera_model_id = SimpleRadialCameraModel::model_id;
  Reconstruction multi_cam;
  SynthesizeDataset(data, &multi_cam);
  SyntheticNoiseOptions noise;
  noise.point2D_stddev = 0.2;
  noise.point3D_stddev = 0.01;
  noise.rig_from_world_translation_stddev = 0.01;
  SynthesizeNoise(noise, &multi_cam);
  for (const auto& [camera_id, _] : multi_cam.Cameras()) {
    Camera& cam = multi_cam.Camera(camera_id);
    cam.SetFocalLength(1.03 * cam.FocalLength());
    cam.SetPrincipalPointX(cam.PrincipalPointX() + 4.0);
  }
  const Reconstruction original = multi_cam;

  BundleAdjustmentConfig multi_config;
  for (const image_t image_id : multi_cam.RegImageIds()) {
    multi_config.AddImage(image_id);
  }
  BundleAdjustmentOptions multi_options;
  multi_options.backend = BundleAdjustmentBackend::CUNLS;
  multi_options.print_summary = false;
  multi_options.refine_focal_length = true;
  multi_options.refine_principal_point = true;
  multi_options.refine_extra_params = false;

  const auto summary =
      CreateDefaultBundleAdjuster(multi_options, multi_config, multi_cam)
          ->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_LT(ReprojectionRMSE(multi_cam), ReprojectionRMSE(original));
  for (const auto& [camera_id, orig_cam] : original.Cameras()) {
    const Camera& updated = multi_cam.Camera(camera_id);
    EXPECT_NE(updated.params[0], orig_cam.params[0]);
    EXPECT_NE(updated.params[1], orig_cam.params[1]);
    EXPECT_EQ(updated.params[3], orig_cam.params[3]);
  }
}

TEST_F(CuNLSBundleAdjusterTest, LargeWorldCoordinates) {
  const Eigen::Vector3d offset(1e6, -2e6, 3e6);
  reconstruction.Transform(Sim3d(1.0, Eigen::Quaterniond::Identity(), offset));
  const double initial_error = ReprojectionRMSE(reconstruction);
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  const double final_error = ReprojectionRMSE(reconstruction);
  EXPECT_TRUE(std::isfinite(final_error));
  EXPECT_LT(final_error, initial_error);
  // A solution left in the centered coordinate system also reprojects well.
  EXPECT_LT((reconstruction.Image(1).ProjectionCenter() - offset).norm(), 10.0);
}

TEST_F(CuNLSBundleAdjusterTest, FarOutlierPointPreservesNormalization) {
  // Place one constant 3D point far in front of two similarly oriented cameras
  // so a raw mean/RMS frame would collapse inlier scale in FP32.
  const Image& ref_image = reconstruction.Image(1);
  const Eigen::Vector3d ref_forward =
      ref_image.CamFromWorld().rotation().inverse() * Eigen::Vector3d(0, 0, 1);
  image_t mate_id = kInvalidImageId;
  double best_dot = -1.0;
  for (const image_t image_id : reconstruction.RegImageIds()) {
    if (image_id == ref_image.ImageId()) {
      continue;
    }
    const Eigen::Vector3d fwd =
        reconstruction.Image(image_id).CamFromWorld().rotation().inverse() *
        Eigen::Vector3d(0, 0, 1);
    const double dot = ref_forward.dot(fwd);
    if (dot > best_dot) {
      best_dot = dot;
      mate_id = image_id;
    }
  }
  ASSERT_GT(best_dot, 0.0);
  const Eigen::Vector3d mate_forward =
      reconstruction.Image(mate_id).CamFromWorld().rotation().inverse() *
      Eigen::Vector3d(0, 0, 1);
  const Eigen::Vector3d far_xyz =
      ref_image.ProjectionCenter() +
      1e6 * (ref_forward + mate_forward).normalized();

  // Keep only the two cameras that see far_xyz in front of them.
  Point3D& outlier = reconstruction.Point3D(1);
  std::vector<TrackElement> to_remove;
  for (const auto& el : outlier.track.Elements()) {
    if (el.image_id != ref_image.ImageId() && el.image_id != mate_id) {
      to_remove.push_back(el);
    }
  }
  for (const auto& el : to_remove) {
    reconstruction.DeleteObservation(el.image_id, el.point2D_idx);
  }
  ASSERT_GE(reconstruction.Point3D(1).track.Length(), 2);
  reconstruction.Point3D(1).xyz = far_xyz;
  for (const auto& el : reconstruction.Point3D(1).track.Elements()) {
    Image& img = reconstruction.Image(el.image_id);
    const auto proj = img.CameraPtr()->ImgFromCam(img.CamFromWorld() * far_xyz);
    ASSERT_TRUE(proj.has_value());
    img.Point2D(el.point2D_idx).xy = *proj;
  }
  config.AddConstantPoint(1);

  const double initial_error = ReprojectionRMSE(reconstruction);
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
  EXPECT_LT(ReprojectionRMSE(reconstruction), initial_error);
}

TEST_F(CuNLSBundleAdjusterTest, InvalidDeviceReturnsFailureWithoutPoisoning) {
  const Reconstruction original = reconstruction;
  options.cunls->gpu_index = "999";
  const auto failed =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  EXPECT_EQ(failed->termination_type, BundleAdjustmentTerminationType::FAILURE);
  ExpectUnchanged(original);

  // Subsequent solve on a valid auto-selected device must still succeed.
  options.cunls->gpu_index = "-1";
  const auto succeeded =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(succeeded->IsSolutionUsable());
  EXPECT_LT(ReprojectionRMSE(reconstruction), ReprojectionRMSE(original));
}

TEST_F(CuNLSBundleAdjusterTest, CancellationDiscardsUpdates) {
  const Reconstruction original = reconstruction;
  int num_checks = 0;
  options.check_if_stopped = [&num_checks]() { return ++num_checks >= 2; };
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::USER_FAILURE);
  EXPECT_GE(num_checks, 2);
  ExpectUnchanged(original);
}

TEST_F(CuNLSBundleAdjusterTest, AllParametersFixed) {
  const Reconstruction original = reconstruction;
  options.refine_focal_length = false;
  options.refine_principal_point = false;
  options.refine_extra_params = false;
  options.refine_sensor_from_rig = false;
  options.refine_rig_from_world = false;
  options.refine_points3D = false;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  EXPECT_EQ(summary->termination_type,
            BundleAdjustmentTerminationType::CONVERGENCE);
  EXPECT_EQ(summary->num_residuals, 0);
  EXPECT_EQ(summary->num_reprojection_observations, 0);
  ExpectUnchanged(original);
}

}  // namespace
}  // namespace colmap
