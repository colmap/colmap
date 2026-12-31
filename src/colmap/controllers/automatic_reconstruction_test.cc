// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/automatic_reconstruction.h"

#include "colmap/feature/types.h"
#include "colmap/retrieval/visual_index.h"
#include "colmap/scene/database.h"
#include "colmap/scene/reconstruction_manager.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <map>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

class ParameterizedAutomaticReconstructionTests
    : public ::testing::TestWithParam<
          AutomaticReconstructionController::Mapper> {};

TEST_P(ParameterizedAutomaticReconstructionTests, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto workspace_path = test_dir / "workspace";
  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(workspace_path);
  CreateDirIfNotExists(image_path);

  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 5;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 200;
  synthetic_dataset_options.num_points2D_without_point3D = 10;
  SynthesizeDataset(synthetic_dataset_options, &gt_reconstruction);
  SynthesizeImages(SyntheticImageOptions(), gt_reconstruction, image_path);

  AutomaticReconstructionController::Options options;
  options.workspace_path = workspace_path;
  options.image_path = image_path;
  options.data_type = AutomaticReconstructionController::DataType::INDIVIDUAL;
  options.quality = AutomaticReconstructionController::Quality::LOW;
  options.camera_mode = CameraMode::AUTO;
  options.dense = false;  // Disable dense reconstruction to avoid GPU
  options.use_gpu = false;
  options.random_seed = 1;
  options.mapper = GetParam();

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  AutomaticReconstructionController controller(options, reconstruction_manager);
  controller.Setup();
  controller.Start();
  controller.Wait();

  EXPECT_EQ(reconstruction_manager->Size(), 1);
  EXPECT_THAT(*reconstruction_manager->Get(0),
              ReconstructionNear(gt_reconstruction,
                                 /*max_rotation_error_deg=*/0.6,
                                 /*max_proj_center_error=*/0.1,
                                 /*max_scale_error=*/std::nullopt,
                                 /*num_obs_tolerance=*/0.9,
                                 /*align=*/true));
}

// TODO: Add GLOBAL mapper test. Currently excluded because the test produces
// fewer observations than expected. The global pipeline is tested separately
// in global_pipeline_test.cc.
INSTANTIATE_TEST_SUITE_P(
    AutomaticReconstructionTests,
    ParameterizedAutomaticReconstructionTests,
    ::testing::Values(AutomaticReconstructionController::Mapper::INCREMENTAL,
                      AutomaticReconstructionController::Mapper::HIERARCHICAL));

class ParameterizedAutomaticReconstructionIntrinsicsTests
    : public ::testing::TestWithParam<
          AutomaticReconstructionController::Mapper> {};

TEST_P(ParameterizedAutomaticReconstructionIntrinsicsTests, FixedIntrinsics) {
  const auto test_dir = CreateTestDir();
  const auto workspace_path = test_dir / "workspace";
  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(workspace_path);
  CreateDirIfNotExists(image_path);

  // Like the benchmark, write the features and matches to the database
  // instead of extracting and matching them. The cameras have no prior focal
  // length, which the global mapper would otherwise calibrate.
  Reconstruction gt_reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 5;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 200;
  std::map<camera_t, std::vector<double>> expected_params;
  {
    auto database = Database::Open(workspace_path / "database.db");
    SynthesizeDataset(
        synthetic_dataset_options, &gt_reconstruction, database.get());
    SyntheticNoiseOptions synthetic_noise_options;
    synthetic_noise_options.point2D_stddev = 0.5;
    SynthesizeNoise(
        synthetic_noise_options, &gt_reconstruction, database.get());
    // Perturb the focal lengths, which refinement or view graph calibration
    // would otherwise move back towards the GT.
    for (Camera camera : database->ReadAllCameras()) {
      ASSERT_FALSE(camera.HasPriorFocalLength());
      camera.SetFocalLength(1.1 * camera.FocalLength());
      database->UpdateCamera(camera);
      expected_params[camera.camera_id] = camera.params;
    }
  }

  AutomaticReconstructionController::Options options;
  options.workspace_path = workspace_path;
  options.image_path = image_path;
  options.extraction = false;
  options.matching = false;
  options.refine_intrinsics = false;
  options.dense = false;
  options.use_gpu = false;
  options.random_seed = 1;
  options.mapper = GetParam();

  auto reconstruction_manager = std::make_shared<ReconstructionManager>();
  AutomaticReconstructionController controller(options, reconstruction_manager);
  controller.Setup();
  controller.Start();
  controller.Wait();

  ASSERT_GE(reconstruction_manager->Size(), 1);
  const Reconstruction& reconstruction = *reconstruction_manager->Get(0);
  ASSERT_EQ(reconstruction.NumRegImages(),
            synthetic_dataset_options.num_rigs *
                synthetic_dataset_options.num_frames_per_rig);
  for (const auto& [camera_id, camera] : reconstruction.Cameras()) {
    EXPECT_EQ(camera.params, expected_params.at(camera_id));
  }
  // View graph calibration is skipped.
  auto database = Database::Open(workspace_path / "database.db");
  for (const auto& [camera_id, _] : expected_params) {
    EXPECT_EQ(database->ReadAllCameraSources(camera_id).count(
                  CameraSource::VIEW_GRAPH),
              0);
  }
}

INSTANTIATE_TEST_SUITE_P(
    AutomaticReconstructionTests,
    ParameterizedAutomaticReconstructionIntrinsicsTests,
    ::testing::Values(AutomaticReconstructionController::Mapper::INCREMENTAL,
                      AutomaticReconstructionController::Mapper::HIERARCHICAL,
                      AutomaticReconstructionController::Mapper::GLOBAL));

TEST(AutomaticReconstructionTests, VocabTreeTieredCrossover) {
  const auto test_dir = CreateTestDir();
  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(image_path);

  // Build a tiny synthetic visual index so the test runs offline and fast.
  const auto vocab_tree_path = test_dir / "vocab_tree.bin";
  {
    auto visual_index = retrieval::VisualIndex::Create();
    retrieval::VisualIndex::BuildOptions build_options;
    build_options.num_visual_words = 8;
    build_options.num_iterations = 10;
    build_options.num_rounds = 1;
    build_options.num_threads = 1;
    visual_index->Build(
        build_options,
        FeatureDescriptorsFloat(FeatureExtractorType::SIFT,
                                FeatureDescriptorsFloatData::Random(64, 128)));
    visual_index->Write(vocab_tree_path);
  }

  // Write four shared SIFT features per image so exhaustive matching produces
  // all C(N, 2) pairs while vocab-tree matching strictly prunes below C(N, 2).
  auto write_seed_db = [&](const std::filesystem::path& db_path,
                           const int num_images,
                           const int num_images_with_descriptors) {
    auto db = Database::Open(db_path);
    const Camera cam = Camera::CreateFromModelId(
        1, SimplePinholeCameraModel::model_id, 1000, 1000, 1000);
    const camera_t cam_id = db->WriteCamera(cam);
    Rig rig;
    rig.AddRefSensor(cam.SensorId());
    const rig_t rig_id = db->WriteRig(rig);
    for (int i = 0; i < num_images; ++i) {
      Image img;
      img.SetName("img_" + std::to_string(i) + ".jpg");
      img.SetCameraId(cam_id);
      const image_t img_id = db->WriteImage(img);
      Frame frame;
      frame.SetRigId(rig_id);
      frame.AddDataId(data_t(cam.SensorId(), img_id));
      db->WriteFrame(frame);

      FeatureKeypoints kps = {FeatureKeypoint(10.0f, 10.0f, 5.0f, 0.0f),
                              FeatureKeypoint(50.0f, 20.0f, 4.0f, 0.0f),
                              FeatureKeypoint(20.0f, 60.0f, 3.0f, 0.0f),
                              FeatureKeypoint(70.0f, 80.0f, 2.0f, 0.0f)};
      FeatureDescriptors desc(FeatureExtractorType::SIFT,
                              FeatureDescriptorsData::Zero(4, 128));
      for (int f = 0; f < 4; ++f) {
        desc.data(f, f * 16) = 200;
        desc.data(f, f * 16 + 1) = 100;
      }
      db->WriteKeypoints(img_id, kps);
      if (i < num_images_with_descriptors) {
        db->WriteDescriptors(img_id, desc);
      }
    }
  };

  auto run_matching = [&](const std::string& name,
                          const int num_images,
                          AutomaticReconstructionController::Quality quality,
                          const std::vector<std::string>& image_names = {},
                          const int num_images_with_descriptors = -1,
                          const bool use_explicit_tree = true) -> size_t {
    const auto ws = test_dir / name;
    CreateDirIfNotExists(ws);
    const auto db_path = ws / "database.db";
    write_seed_db(db_path,
                  num_images,
                  num_images_with_descriptors < 0
                      ? num_images
                      : num_images_with_descriptors);

    AutomaticReconstructionController::Options options;
    options.workspace_path = ws;
    options.image_path = image_path;
    options.data_type = AutomaticReconstructionController::DataType::INDIVIDUAL;
    options.quality = quality;
    options.image_names = image_names;
    if (use_explicit_tree) {
      options.vocab_tree_path = vocab_tree_path;
    }
    options.extraction = false;
    options.matching = true;
    options.sparse = false;
    options.dense = false;
    options.use_gpu = false;
    options.num_threads = 2;

    auto manager = std::make_shared<ReconstructionManager>();
    AutomaticReconstructionController controller(options, manager);
    controller.Setup();
    controller.Start();
    controller.Wait();

    auto db = Database::Open(db_path);
    return db->NumMatchedImagePairs();
  };

  // Exact LOW boundary (2 * 25 = 50):
  // - N = 50 stays exhaustive (all 50*49/2 = 1225 pairs).
  // - N = 51 switches LOW to vocab_tree (< 51*50/2 = 1275 pairs), while MEDIUM
  //   (crossover 2 * 50 = 100) still stays exhaustive (all 1275 pairs).
  EXPECT_EQ(
      run_matching(
          "ws_low_50", 50, AutomaticReconstructionController::Quality::LOW),
      50u * 49u / 2u);
  const size_t low_51 = run_matching(
      "ws_low_51", 51, AutomaticReconstructionController::Quality::LOW);
  const size_t med_51 = run_matching(
      "ws_med_51", 51, AutomaticReconstructionController::Quality::MEDIUM);
  EXPECT_GT(low_51, 0u);
  EXPECT_LT(low_51, 51u * 50u / 2u);
  EXPECT_EQ(med_51, 51u * 50u / 2u);

  // Supplying a small image_names list must not flip a 51-image database back
  // to exhaustive matching over all 51 images.
  const size_t low_51_subset =
      run_matching("ws_low_51_subset",
                   51,
                   AutomaticReconstructionController::Quality::LOW,
                   {"img_0.jpg", "img_1.jpg"});
  EXPECT_EQ(low_51_subset, low_51);

  // Missing descriptors on one image must be skipped cleanly by
  // VocabTreePairGenerator instead of throwing UNDEFINED.
  const size_t low_51_missing_one =
      run_matching("ws_low_51_missing_one",
                   51,
                   AutomaticReconstructionController::Quality::LOW,
                   {},
                   /*num_images_with_descriptors=*/50);
  EXPECT_GT(low_51_missing_one, 0u);
  EXPECT_LT(low_51_missing_one, 51u * 50u / 2u);

  // Descriptorless databases (e.g., keypoint-only FlexGlue) fall back cleanly
  // to exhaustive matching without touching the default vocab tree.
  const size_t low_51_no_desc =
      run_matching("ws_low_51_no_desc",
                   51,
                   AutomaticReconstructionController::Quality::LOW,
                   {},
                   /*num_images_with_descriptors=*/0,
                   /*use_explicit_tree=*/false);
  EXPECT_EQ(low_51_no_desc, 51u * 50u / 2u);
}

}  // namespace
}  // namespace colmap
