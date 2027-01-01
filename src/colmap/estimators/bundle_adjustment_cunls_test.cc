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
  EXPECT_TRUE(options.Check());
  options.cunls->prior_position_loss_scale = 0.0;
  EXPECT_FALSE(options.Check());
  options.cunls->prior_position_loss_scale = 1.0;
  options.pose_prior.use_position = false;
  options.camera_bounds.mode = CameraParamBoundsMode::ON;
  EXPECT_TRUE(options.Check());
  options.cunls->loss_function_type = CeresLossFunctionType::SOFT_L1;
  options.cunls->loss_function_scale = 1.0;
  options.cunls->loss_function_weight = 2.0;
  EXPECT_TRUE(options.Check());
  options.cunls->loss_function_scale = 0.0;
  EXPECT_FALSE(options.Check());
  options.cunls->loss_function_scale = 1.0;
  options.cunls->loss_function_weight = 0.0;
  EXPECT_FALSE(options.Check());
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

TEST_F(CuNLSBundleAdjusterTest, HandlesBehindCameraInitialObservation) {
  // Move one outlier 3D point behind the first camera so an initial
  // observation fails cheirality (common right after registration in local BA).
  const point3D_t outlier_id = *reconstruction.Point3DIds().begin();
  const Image& first_img =
      reconstruction.Image(*reconstruction.RegImageIds().begin());
  reconstruction.Point3D(outlier_id).xyz =
      Inverse(first_img.CamFromWorld()) * Eigen::Vector3d(0.0, 0.0, -2.0);
  options.cunls->loss_function_type = CeresLossFunctionType::SOFT_L1;
  const auto summary =
      CreateDefaultBundleAdjuster(options, config, reconstruction)->Solve();
  ASSERT_TRUE(summary->IsSolutionUsable());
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

}  // namespace
}  // namespace colmap
