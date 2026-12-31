// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/view_graph_calibration.h"

#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/math/random.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/models.h"
#include "colmap/util/hash_containers.h"

#include <algorithm>
#include <limits>

#include <gtest/gtest.h>

namespace colmap {
namespace {

// By default, the synthetic frames all look at the world origin, so the optical
// axes of the cameras intersect in a common point. This is a degenerate
// configuration, in which focal lengths cannot be recovered from fundamental
// matrices. Offsetting the non-reference sensors of each rig breaks it.
SyntheticDatasetOptions CalibrationDatasetOptions() {
  SyntheticDatasetOptions options;
  options.num_rigs = 5;
  options.num_cameras_per_rig = 2;
  options.num_frames_per_rig = 1;
  options.sensor_from_rig_translation_stddev = 0.5;
  options.num_points3D = 200;
  options.camera_model_id = SimplePinholeCameraModel::model_id;
  options.camera_params = {1280, 512, 384};
  options.camera_has_prior_focal_length = false;
  return options;
}

// Randomly perturbs the focal lengths of all cameras by up to 25%.
void PerturbFocalLengths(Database& database) {
  for (Camera camera : database.ReadAllCameras()) {
    camera.SetFocalLength(camera.MeanFocalLength() *
                          RandomUniformReal(0.8, 1.25));
    camera.source = CameraSource::GUESS;
    database.UpdateCamera(camera);
  }
}

// Expects all cameras to be calibrated by view graph calibration to their
// ground truth focal lengths.
void ExpectCalibratedFocalLengths(const Reconstruction& gt_reconstruction,
                                  const Database& database) {
  for (const auto& [camera_id, gt_camera] : gt_reconstruction.Cameras()) {
    const Camera camera = database.ReadCamera(camera_id);
    EXPECT_TRUE(camera.HasPriorFocalLength());
    EXPECT_EQ(camera.source, CameraSource::VIEW_GRAPH);
    EXPECT_NEAR(camera.MeanFocalLength(), gt_camera.MeanFocalLength(), 1.0);
  }
}

TEST(CalibrateViewGraph, Nominal) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SynthesizeDataset(
      CalibrationDatasetOptions(), &reconstruction, database.get());

  PerturbFocalLengths(*database);

  ViewGraphCalibrationOptions calib_options;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  ExpectCalibratedFocalLengths(reconstruction, *database);

  // Verify pairs are now CALIBRATED with valid E matrices and relative poses.
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    EXPECT_EQ(tvg.config, TwoViewGeometry::CALIBRATED);
    EXPECT_TRUE(tvg.E.has_value());
    EXPECT_TRUE(tvg.cam2_from_cam1.has_value());
  }

  // Re-running view graph calibration should succeed and use the original
  // non-VIEW_GRAPH calibrations as input rather than compounding on previous
  // output or rebuilding F from the GUESS cameras.
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));
  ExpectCalibratedFocalLengths(reconstruction, *database);
}

TEST(CalibrateViewGraph, PriorFocalLength) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  SyntheticDatasetOptions options;
  options.num_rigs = 10;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 1;
  options.num_points3D = 200;
  options.camera_model_id = SimplePinholeCameraModel::model_id;
  options.camera_params = {1280, 512, 384};
  options.camera_has_prior_focal_length = true;

  Reconstruction reconstruction;
  SynthesizeDataset(options, &reconstruction, database.get());

  // Store original focal lengths (which have priors).
  NodeHashMap<camera_t, double> original_focals;
  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    original_focals[camera_id] = camera.MeanFocalLength();
  }

  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  // Verify cameras with priors are unchanged and not duplicated as VIEW_GRAPH.
  for (const auto& [camera_id, original_focal] : original_focals) {
    const Camera camera = database->ReadCamera(camera_id);
    EXPECT_EQ(camera.MeanFocalLength(), original_focal);
    EXPECT_EQ(camera.source, CameraSource::USER);
    EXPECT_FALSE(
        database->ExistsCameraSource(camera_id, CameraSource::VIEW_GRAPH));
  }
}

TEST(CalibrateViewGraph, ConfigTagging) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SynthesizeDataset(
      CalibrationDatasetOptions(), &reconstruction, database.get());
  PerturbFocalLengths(*database);

  // Add large noise to F matrices for 3 pairs to ensure they become degenerate.
  FlatHashSet<image_pair_t> perturbed_pairs;
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    if (perturbed_pairs.size() >= 3) break;
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    TwoViewGeometry perturbed_tvg = tvg;
    perturbed_tvg.F.value() += Eigen::Matrix3d::Constant(1.0);
    database->UpdateTwoViewGeometry(image_id1, image_id2, perturbed_tvg);
    perturbed_pairs.insert(pair_id);
  }

  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  // Verify perturbed pairs became DEGENERATE, others became CALIBRATED.
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    if (perturbed_pairs.count(pair_id)) {
      EXPECT_EQ(tvg.config, TwoViewGeometry::DEGENERATE);
    } else {
      EXPECT_EQ(tvg.config, TwoViewGeometry::CALIBRATED);
    }
  }

  // Verify the outlier pairs do not affect the calibrated focal lengths.
  ExpectCalibratedFocalLengths(reconstruction, *database);
}

TEST(CalibrateViewGraph, SharedCameras) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  // Multiple frames per rig, so that image pairs share the same camera.
  SyntheticDatasetOptions options = CalibrationDatasetOptions();
  options.num_rigs = 2;
  options.num_frames_per_rig = 5;
  Reconstruction reconstruction;
  SynthesizeDataset(options, &reconstruction, database.get());
  PerturbFocalLengths(*database);

  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  EXPECT_EQ(reconstruction.NumCameras(), 4);
  ExpectCalibratedFocalLengths(reconstruction, *database);
}

TEST(CalibrateViewGraph, MinNumInliers) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SynthesizeDataset(
      CalibrationDatasetOptions(), &reconstruction, database.get());
  PerturbFocalLengths(*database);
  const std::vector<Camera> perturbed_cameras = database->ReadAllCameras();

  // No pair has enough inliers to be optimized, so all cameras remain
  // uncalibrated.
  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  calib_options.min_num_inliers = std::numeric_limits<int>::max();
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  for (const Camera& perturbed_camera : perturbed_cameras) {
    const Camera camera = database->ReadCamera(perturbed_camera.camera_id);
    EXPECT_EQ(camera.source, CameraSource::GUESS);
    EXPECT_EQ(camera.params, perturbed_camera.params);
  }
}

TEST(CalibrateViewGraph, MinNumInliersMixed) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SynthesizeDataset(
      CalibrationDatasetOptions(), &reconstruction, database.get());
  PerturbFocalLengths(*database);

  // Corrupt the F matrices of 3 pairs and reduce their inliers below the
  // threshold, so that they are excluded from the optimization.
  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  FlatHashSet<image_pair_t> low_inlier_pairs;
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    if (low_inlier_pairs.size() >= 3) break;
    ASSERT_GE(tvg.inlier_matches.size(),
              static_cast<size_t>(calib_options.min_num_inliers));
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    TwoViewGeometry corrupted_tvg = tvg;
    corrupted_tvg.F.value() += Eigen::Matrix3d::Constant(1.0);
    corrupted_tvg.inlier_matches.resize(calib_options.min_num_inliers - 1);
    database->UpdateTwoViewGeometry(image_id1, image_id2, corrupted_tvg);
    low_inlier_pairs.insert(pair_id);
  }

  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  // The low-inlier pairs are still evaluated and tagged as DEGENERATE.
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    if (low_inlier_pairs.count(pair_id)) {
      EXPECT_EQ(tvg.config, TwoViewGeometry::DEGENERATE);
    } else {
      EXPECT_EQ(tvg.config, TwoViewGeometry::CALIBRATED);
    }
  }

  ExpectCalibratedFocalLengths(reconstruction, *database);
}

TEST(CalibrateViewGraph, InvalidFundamentalMatrix) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SynthesizeDataset(
      CalibrationDatasetOptions(), &reconstruction, database.get());
  PerturbFocalLengths(*database);

  // Set the F matrices of 2 pairs with enough inliers to zero and NaN.
  std::vector<image_pair_t> invalid_pairs;
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    if (invalid_pairs.size() >= 2) break;
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    TwoViewGeometry invalid_tvg = tvg;
    invalid_tvg.F = Eigen::Matrix3d::Constant(
        invalid_pairs.empty() ? 0.0 : std::numeric_limits<double>::quiet_NaN());
    database->UpdateTwoViewGeometry(image_id1, image_id2, invalid_tvg);
    invalid_pairs.push_back(pair_id);
  }

  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  // The invalid pairs are excluded from the optimization and tagged as
  // DEGENERATE.
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    if (std::find(invalid_pairs.begin(), invalid_pairs.end(), pair_id) !=
        invalid_pairs.end()) {
      EXPECT_EQ(tvg.config, TwoViewGeometry::DEGENERATE);
    } else {
      EXPECT_EQ(tvg.config, TwoViewGeometry::CALIBRATED);
    }
  }

  ExpectCalibratedFocalLengths(reconstruction, *database);
}

TEST(CalibrateViewGraph, InvalidOptions) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  {
    ViewGraphCalibrationOptions calib_options;
    calib_options.min_num_inliers = -1;
    EXPECT_ANY_THROW(CalibrateViewGraph(calib_options, database.get()));
  }
  {
    ViewGraphCalibrationOptions calib_options;
    calib_options.warmup_loss_function_scale = 0;
    EXPECT_ANY_THROW(CalibrateViewGraph(calib_options, database.get()));
  }
  {
    ViewGraphCalibrationOptions calib_options;
    calib_options.loss_function_scale = 0;
    EXPECT_ANY_THROW(CalibrateViewGraph(calib_options, database.get()));
  }
}

TEST(CalibrateViewGraph, RelativePoseReestimation) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SynthesizeDataset(
      CalibrationDatasetOptions(), &reconstruction, database.get());

  // Store ground truth relative poses and perturb them in the database.
  // The perturbation must exceed test thresholds (0.1 rad rotation, 0.1
  // normalized translation error) to ensure re-estimation actually runs.
  NodeHashMap<image_pair_t, Rigid3d> gt_poses;
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    const auto [image_id1, image_id2] = PairIdToImagePair(pair_id);
    const Image& image1 = reconstruction.Image(image_id1);
    const Image& image2 = reconstruction.Image(image_id2);
    gt_poses[pair_id] = image2.CamFromWorld() * Inverse(image1.CamFromWorld());

    // Perturb the relative pose stored in database.
    TwoViewGeometry perturbed_tvg = tvg;
    if (perturbed_tvg.cam2_from_cam1.has_value()) {
      const Rigid3d perturbation(
          Eigen::Quaterniond(
              Eigen::AngleAxisd(RandomUniformReal(0.3, 0.7),
                                Eigen::Vector3d(RandomUniformReal(-1.0, 1.0),
                                                RandomUniformReal(-1.0, 1.0),
                                                RandomUniformReal(-1.0, 1.0))
                                    .normalized())),
          Eigen::Vector3d(RandomUniformReal(-1.0, 1.0),
                          RandomUniformReal(-1.0, 1.0),
                          RandomUniformReal(-1.0, 1.0)));
      perturbed_tvg.cam2_from_cam1 =
          perturbation * *perturbed_tvg.cam2_from_cam1;
      perturbed_tvg.cam2_from_cam1->translation().normalize();
    }
    database->UpdateTwoViewGeometry(image_id1, image_id2, perturbed_tvg);
  }

  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = true;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  // Verify relative poses are estimated correctly.
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    if (tvg.config != TwoViewGeometry::CALIBRATED) continue;

    ASSERT_TRUE(tvg.cam2_from_cam1.has_value());
    EXPECT_NEAR(tvg.cam2_from_cam1->translation().norm(), 1.0, 1e-6);

    // Normalize ground truth translation since estimated pose has unit scale.
    const Rigid3d& gt_pose = gt_poses.at(pair_id);
    const Rigid3d gt_pose_normalized(gt_pose.rotation(),
                                     gt_pose.translation().normalized());
    EXPECT_THAT(*tvg.cam2_from_cam1,
                Rigid3dNear(gt_pose_normalized, 0.01, 0.01));
  }
}

TEST(CalibrateViewGraph, SphericalCamerasAreIgnored) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  // Spherical (omnidirectional) cameras have no focal length and produce
  // CALIBRATED two-view geometries without a fundamental matrix. View graph
  // calibration must skip them gracefully instead of trying to optimize a
  // (non-existent) focal length.
  SyntheticDatasetOptions options;
  options.num_rigs = 10;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 1;
  options.num_points3D = 200;
  options.camera_model_id = EquirectangularCameraModel::model_id;
  options.camera_width = 1000;
  options.camera_height = 500;
  options.camera_params = {1000, 500};

  Reconstruction reconstruction;
  SynthesizeDataset(options, &reconstruction, database.get());

  // Store original camera parameters to verify they remain untouched.
  NodeHashMap<camera_t, std::vector<double>> original_params;
  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    original_params[camera_id] = camera.params;
  }

  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  // Spherical camera parameters must be left unchanged.
  for (const auto& [camera_id, params] : original_params) {
    const Camera camera = database->ReadCamera(camera_id);
    EXPECT_TRUE(camera.IsSpherical());
    EXPECT_EQ(camera.params, params);
  }

  // Spherical pairs stay CALIBRATED with valid E matrices and no F matrix.
  for (const auto& [pair_id, tvg] : database->ReadTwoViewGeometries()) {
    EXPECT_EQ(tvg.config, TwoViewGeometry::CALIBRATED);
    EXPECT_TRUE(tvg.E.has_value());
    EXPECT_FALSE(tvg.F.has_value());
  }
}

TEST(CalibrateViewGraph, FisheyeCamerasAreIgnored) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  // A fisheye camera projects angularly, so its focal length cannot be
  // recovered from a fundamental matrix. View graph calibration must skip it
  // entirely, leaving both its parameters and its focal length prior flag
  // untouched, rather than reporting a focal length it never optimized.
  SyntheticDatasetOptions options;
  options.num_rigs = 10;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 1;
  options.num_points3D = 200;
  options.camera_model_id = OpenCVFisheyeCameraModel::model_id;
  options.camera_params = {1280, 1280, 512, 384, 0, 0, 0, 0};
  options.camera_has_prior_focal_length = false;

  Reconstruction reconstruction;
  SynthesizeDataset(options, &reconstruction, database.get());

  // Store original camera parameters to verify they remain untouched.
  NodeHashMap<camera_t, std::vector<double>> original_params;
  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    original_params[camera_id] = camera.params;
  }

  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  for (const auto& [camera_id, params] : original_params) {
    const Camera camera = database->ReadCamera(camera_id);
    ASSERT_TRUE(camera.IsPerspectiveFisheye());
    EXPECT_EQ(camera.params, params);
    // Never calibrated, so it must not be marked as having a prior focal
    // length, which would make downstream stages trust an unestimated value.
    EXPECT_FALSE(camera.HasPriorFocalLength());
  }
}

TEST(CalibrateViewGraph, RejectedAndUnconnectedCamerasRemainGuess) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Reconstruction reconstruction;
  SynthesizeDataset(
      CalibrationDatasetOptions(), &reconstruction, database.get());

  // Perturb camera 1's initial GUESS focal length so that the optimized/initial
  // ratio exceeds max_focal_length_ratio and camera 1 gets rejected, while
  // camera 2 has small noise within the allowed ratio.
  const camera_t rejected_camera_id = 1;
  {
    Camera camera = database->ReadCamera(rejected_camera_id);
    camera.SetFocalLength(1230.0);
    camera.source = CameraSource::GUESS;
    database->UpdateCamera(camera);
  }
  const camera_t valid_camera_id = 2;
  {
    Camera camera = database->ReadCamera(valid_camera_id);
    camera.SetFocalLength(1260.0);
    camera.source = CameraSource::GUESS;
    database->UpdateCamera(camera);
  }

  // Add an unconnected GUESS camera with no image pairs.
  Camera unconnected_camera =
      Camera::CreateFromModelId(kInvalidCameraId,
                                SimplePinholeCameraModel::model_id,
                                /*focal_length=*/1000.0,
                                /*width=*/1024,
                                /*height=*/768);
  unconnected_camera.source = CameraSource::GUESS;
  const camera_t unconnected_camera_id =
      database->WriteCamera(unconnected_camera);

  ViewGraphCalibrationOptions calib_options;
  calib_options.reestimate_relative_pose = false;
  calib_options.min_focal_length_ratio = 0.98;
  calib_options.max_focal_length_ratio = 1.02;
  EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));

  // Valid connected camera is promoted to VIEW_GRAPH.
  const Camera valid_camera = database->ReadCamera(valid_camera_id);
  EXPECT_EQ(valid_camera.source, CameraSource::VIEW_GRAPH);
  EXPECT_TRUE(valid_camera.HasPriorFocalLength());
  EXPECT_NEAR(valid_camera.MeanFocalLength(), 1280.0, 1.0);

  // Rejected camera stays GUESS and has no VIEW_GRAPH calibration.
  const Camera rejected_camera = database->ReadCamera(rejected_camera_id);
  EXPECT_EQ(rejected_camera.source, CameraSource::GUESS);
  EXPECT_FALSE(rejected_camera.HasPriorFocalLength());
  EXPECT_EQ(rejected_camera.MeanFocalLength(), 1230.0);
  EXPECT_FALSE(database->ExistsCameraSource(rejected_camera_id,
                                            CameraSource::VIEW_GRAPH));

  // Unconnected camera stays GUESS and has no VIEW_GRAPH calibration.
  const Camera read_unconnected = database->ReadCamera(unconnected_camera_id);
  EXPECT_EQ(read_unconnected.source, CameraSource::GUESS);
  EXPECT_FALSE(read_unconnected.HasPriorFocalLength());
  EXPECT_EQ(read_unconnected.MeanFocalLength(), 1000.0);
  EXPECT_FALSE(database->ExistsCameraSource(unconnected_camera_id,
                                            CameraSource::VIEW_GRAPH));
}

TEST(CalibrateViewGraph, SharedCameraFocalSweepInitialization) {
  for (const double prior_scale : {0.35, 2.8}) {
    SCOPED_TRACE(prior_scale);
    auto database = Database::Open(kInMemorySqliteDatabasePath);

    SyntheticDatasetOptions options = CalibrationDatasetOptions();
    options.num_rigs = 1;
    options.num_cameras_per_rig = 2;
    options.num_frames_per_rig = 8;
    Reconstruction reconstruction;
    SynthesizeDataset(options, &reconstruction, database.get());

    for (Camera camera : database->ReadAllCameras()) {
      camera.SetFocalLength(camera.MeanFocalLength() * prior_scale);
      camera.source = CameraSource::GUESS;
      database->UpdateCamera(camera);
    }

    // With 0 Ceres iterations, verify the closed-form sweep itself seeds the
    // non-reference shared camera near the ground-truth focal length (1280).
    ViewGraphCalibrationOptions init_only_options;
    init_only_options.reestimate_relative_pose = false;
    init_only_options.solver_options.max_num_iterations = 0;
    ASSERT_TRUE(CalibrateViewGraph(init_only_options, database.get()));
    for (const auto& [camera_id, gt_camera] : reconstruction.Cameras()) {
      const Camera camera = database->ReadCamera(camera_id);
      EXPECT_EQ(camera.source, CameraSource::VIEW_GRAPH);
      EXPECT_NEAR(camera.MeanFocalLength(), gt_camera.MeanFocalLength(), 40.0);
    }

    // Full optimization converges to within 1 px of ground truth.
    ViewGraphCalibrationOptions calib_options;
    calib_options.reestimate_relative_pose = false;
    EXPECT_TRUE(CalibrateViewGraph(calib_options, database.get()));
    ExpectCalibratedFocalLengths(reconstruction, *database);
  }
}

TEST(CalibrateViewGraph, SharedCameraConditionedHistogramFallback) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);

  // Single uncalibrated shared camera with 16 images.
  const double kTrueFocal = 1280.0;
  const double kPriorFocal = 640.0;
  const Eigen::Vector2d kPP(512.0, 384.0);
  Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, kPriorFocal, 1024, 768);
  camera.source = CameraSource::GUESS;
  const camera_t camera_id = database->WriteCamera(camera);

  Rig rig;
  rig.AddRefSensor(camera.SensorId());
  database->WriteRig(rig);

  std::vector<image_t> image_ids;
  for (int i = 0; i < 16; ++i) {
    Image image;
    image.SetName("img_" + std::to_string(i) + ".jpg");
    image.SetCameraId(camera_id);
    image_ids.push_back(database->WriteImage(image));
  }

  Eigen::Matrix3d K_true = Eigen::Matrix3d::Identity();
  K_true(0, 0) = kTrueFocal;
  K_true(1, 1) = kTrueFocal;
  K_true(0, 2) = kPP(0);
  K_true(1, 2) = kPP(1);
  const Eigen::Matrix3d K_true_inv = K_true.inverse();

  auto write_f_pair = [&](int a, int b, const Eigen::Matrix3d& F, int inliers) {
    TwoViewGeometry tvg;
    tvg.config = TwoViewGeometry::UNCALIBRATED;
    tvg.F = F;
    tvg.inlier_matches.resize(inliers);
    database->WriteTwoViewGeometry(image_ids[a], image_ids[b], tvg);
  };

  // 15 high-inlier pure-translation pairs along X: E(r) = [[0,0,0],[0,0,-r],
  // [0,r,0]] has s1 == s2 for every focal ratio r, so the median curve is
  // completely flat (median_rise == 0) and forces the conditioned histogram.
  const Eigen::Matrix3d E_flat = CrossProductMatrix(Eigen::Vector3d(1, 0, 0));
  const Eigen::Matrix3d F_flat = K_true_inv.transpose() * E_flat * K_true_inv;
  int pair_count = 0;
  for (int i = 0; i < 6 && pair_count < 15; ++i) {
    for (int j = i + 1; j < 6 && pair_count < 15; ++j) {
      write_f_pair(i, j, F_flat, /*inliers=*/300);
      ++pair_count;
    }
  }

  // 6 well-conditioned rotated pairs whose essential manifold residual has a
  // sharp interior minimum at kTrueFocal (ratio 2.0 relative to kPriorFocal).
  for (int i = 0; i < 6; ++i) {
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(0.4 + 0.05 * i,
                          Eigen::Vector3d(0.3, 1.0, 0.2 * (i - 2)).normalized())
            .toRotationMatrix();
    const Eigen::Vector3d t =
        Eigen::Vector3d(1.0, 0.3 * (i - 2), 0.7).normalized();
    const Eigen::Matrix3d E_sharp = CrossProductMatrix(t) * R;
    const Eigen::Matrix3d F_sharp =
        K_true_inv.transpose() * E_sharp * K_true_inv;
    write_f_pair(6 + i, 12 + (i % 4), F_sharp, /*inliers=*/120);
  }

  // Also inject 1 high-weight sharp outlier preferring ratio 0.5 (focal 320);
  // unweighted cluster support must reject it in favor of the 6 consistent
  // pairs at kTrueFocal.
  {
    Eigen::Matrix3d K_bad = K_true;
    K_bad(0, 0) = 320.0;
    K_bad(1, 1) = 320.0;
    const Eigen::Matrix3d K_bad_inv = K_bad.inverse();
    const Eigen::Matrix3d R =
        Eigen::AngleAxisd(0.9, Eigen::Vector3d(0, 1, 0)).toRotationMatrix();
    const Eigen::Matrix3d E_bad =
        CrossProductMatrix(Eigen::Vector3d(0, 0, 1)) * R;
    write_f_pair(12, 13, K_bad_inv.transpose() * E_bad * K_bad_inv, 400);
  }

  // With 0 Ceres iterations, the conditioned histogram alone must seed near
  // kTrueFocal = 1280 (far from the prior 640 and outlier 320).
  ViewGraphCalibrationOptions init_only_options;
  init_only_options.reestimate_relative_pose = false;
  init_only_options.solver_options.max_num_iterations = 0;
  ASSERT_TRUE(CalibrateViewGraph(init_only_options, database.get()));
  const Camera seeded = database->ReadCamera(camera_id);
  EXPECT_EQ(seeded.source, CameraSource::VIEW_GRAPH);
  EXPECT_NEAR(seeded.MeanFocalLength(), kTrueFocal, 40.0);

  // Degenerate narrow ratio bounds must not trigger UB or fail calibration.
  ViewGraphCalibrationOptions narrow_options;
  narrow_options.reestimate_relative_pose = false;
  narrow_options.min_focal_length_ratio = 1.0;
  narrow_options.max_focal_length_ratio = 1.0 + 1e-10;
  EXPECT_TRUE(CalibrateViewGraph(narrow_options, database.get()));
}

}  // namespace
}  // namespace colmap
