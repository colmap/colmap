// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/rig.h"

#include "colmap/geometry/rigid3_matchers.h"
#include "colmap/math/random_eigen.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/synthetic.h"
#include "colmap/util/testing.h"

#include <fstream>
#include <locale>
#include <tuple>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

std::filesystem::path WriteTestConfig(const std::string& config) {
  const auto file_path = CreateTestDir() / "config.json";
  std::ofstream file(file_path);
  file << config << '\n';
  return file_path;
}

// Custom numpunct facet that uses comma as decimal separator, for testing
// locale independence without requiring a specific system locale.
struct CommaDecimalFacet : std::numpunct<char> {
 protected:
  char do_decimal_point() const override { return ','; }
};

TEST(ReadRigConfig, Empty) {
  EXPECT_THAT(ReadRigConfig(WriteTestConfig("[]")), testing::IsEmpty());
}

TEST(ReadRigConfig, InvalidJson) {
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig("")));
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig("[{")));
}

TEST(ReadRigConfig, MissingImagePrefix) {
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig(R"(
          [
            {
              "cameras": [
                {
                    "ref_sensor": true,
                }
              ]
            }
          ]
          )")));
}

TEST(ReadRigConfig, InvalidRefSensor) {
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig(R"(
          [
            {
              "cameras": [
                {
                    "image_prefix": "rig1/camera1/",
                    "ref_sensor": true,
                },
                {
                    "image_prefix": "rig1/camera2/",
                    "ref_sensor": true,
                }
              ]
            }
          ]
          )")));
  EXPECT_ANY_THROW(ReadRigConfig(WriteTestConfig(R"(
              [
                {
                  "cameras": [
                    {
                        "image_prefix": "rig1/camera1/",
                    },
                    {
                        "image_prefix": "rig1/camera2/",
                    }
                  ]
                }
              ]
              )")));
}

TEST(ReadRigConfig, Nominal) {
  const std::vector<RigConfig> configs = ReadRigConfig(WriteTestConfig(R"(
[
  {
    "cameras": [
      {
          "image_prefix": "rig1/camera1/",
          "ref_sensor": true,
          "camera_model_name": "OPENCV",
          "camera_params": [640, 480, 320, 240, 0.1, 0.2, 0.3, 0.4]
      },
      {
          "image_prefix": "rig1/camera2/",
          "cam_from_rig_rotation": [0, 1, 0, 0],
          "cam_from_rig_translation": [1, 2, 3]
      }
    ]
  },
  {
    "cameras": [
      {
          "image_prefix": "rig2/camera1/",
          "ref_sensor": true
      },
      {
          "image_prefix": "rig2/camera2/"
      }
    ]
  }
]
)"));
  ASSERT_EQ(configs.size(), 2);
  ASSERT_EQ(configs[0].cameras.size(), 2);
  ASSERT_EQ(configs[1].cameras.size(), 2);

  EXPECT_EQ(configs[0].cameras[0].image_prefix, "rig1/camera1/");
  EXPECT_TRUE(configs[0].cameras[0].ref_sensor);
  ASSERT_FALSE(configs[0].cameras[0].cam_from_rig.has_value());
  ASSERT_TRUE(configs[0].cameras[0].camera.has_value());
  EXPECT_EQ(configs[0].cameras[0].camera->model_id, CameraModelId::kOpenCV);
  EXPECT_TRUE(configs[0].cameras[0].camera->HasPriorFocalLength());
  EXPECT_EQ(configs[0].cameras[0].camera->source, CameraSource::USER);
  EXPECT_THAT(configs[0].cameras[0].camera->params,
              testing::ElementsAre(640, 480, 320, 240, 0.1, 0.2, 0.3, 0.4));

  EXPECT_EQ(configs[0].cameras[1].image_prefix, "rig1/camera2/");
  EXPECT_FALSE(configs[0].cameras[1].ref_sensor);
  ASSERT_TRUE(configs[0].cameras[1].cam_from_rig.has_value());
  EXPECT_EQ(configs[0].cameras[1].cam_from_rig->rotation().coeffs(),
            Eigen::Vector4d(1, 0, 0, 0));
  EXPECT_EQ(configs[0].cameras[1].cam_from_rig->translation(),
            Eigen::Vector3d(1, 2, 3));
  ASSERT_FALSE(configs[0].cameras[1].camera.has_value());

  EXPECT_EQ(configs[1].cameras[0].image_prefix, "rig2/camera1/");
  EXPECT_TRUE(configs[1].cameras[0].ref_sensor);
  ASSERT_FALSE(configs[1].cameras[0].cam_from_rig.has_value());
  ASSERT_FALSE(configs[1].cameras[0].camera.has_value());

  EXPECT_EQ(configs[1].cameras[1].image_prefix, "rig2/camera2/");
  EXPECT_FALSE(configs[1].cameras[1].ref_sensor);
  ASSERT_FALSE(configs[1].cameras[1].cam_from_rig.has_value());
  ASSERT_FALSE(configs[1].cameras[1].camera.has_value());
}

TEST(ReadRigConfig, LocaleIndependence) {
  // Install a global locale that uses comma as decimal separator.
  const std::locale original_locale = std::locale::global(
      std::locale(std::locale::classic(), new CommaDecimalFacet));

  const std::vector<RigConfig> configs = ReadRigConfig(WriteTestConfig(R"(
[
  {
    "cameras": [
      {
          "image_prefix": "rig1/camera1/",
          "ref_sensor": true,
          "camera_model_name": "OPENCV",
          "camera_params": [640.5, 480.25, 320.125, 240.0625, 0.1, 0.2, 0.3, 0.4]
      },
      {
          "image_prefix": "rig1/camera2/",
          "cam_from_rig_rotation": [0.5, 0.5, 0.5, 0.5],
          "cam_from_rig_translation": [1.5, 2.25, 3.125]
      }
    ]
  }
]
)"));
  ASSERT_EQ(configs.size(), 1);
  ASSERT_EQ(configs[0].cameras.size(), 2);

  ASSERT_TRUE(configs[0].cameras[0].camera.has_value());
  EXPECT_THAT(configs[0].cameras[0].camera->params,
              testing::ElementsAre(
                  640.5, 480.25, 320.125, 240.0625, 0.1, 0.2, 0.3, 0.4));

  ASSERT_TRUE(configs[0].cameras[1].cam_from_rig.has_value());
  EXPECT_EQ(configs[0].cameras[1].cam_from_rig->rotation().coeffs(),
            Eigen::Vector4d(0.5, 0.5, 0.5, 0.5));
  EXPECT_EQ(configs[0].cameras[1].cam_from_rig->translation(),
            Eigen::Vector3d(1.5, 2.25, 3.125));

  // Restore original locale.
  std::locale::global(original_locale);
}

void CreateTestData(int num_frames,
                    int num_cameras_per_rig,
                    Database* database,
                    Reconstruction* reconstruction) {
  // Create a synthetic dataset with one trivial rig per camera, so that the
  // images of each camera in the rig config have their own camera.
  SyntheticDatasetOptions options;
  options.num_rigs = num_cameras_per_rig;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = num_frames;
  SynthesizeDataset(options, reconstruction, database);

  // Manually overwrite the image names to match the expected rig config.
  std::map<camera_t, int> camera_id_to_idx;
  std::map<camera_t, int> camera_id_to_num_images;
  for (auto& image : database->ReadAllImages()) {
    const int camera_idx =
        camera_id_to_idx
            .emplace(image.CameraId(),
                     static_cast<int>(camera_id_to_idx.size()))
            .first->second;
    const int frame_idx = ++camera_id_to_num_images[image.CameraId()];
    image.SetName("camera" + std::to_string(camera_idx) + "_frame" +
                  std::to_string(frame_idx));
    reconstruction->Image(image.ImageId()).SetName(image.Name());
    database->UpdateImage(image);
  }
}

TEST(ApplyRigConfig, WithReconstruction) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/5,
      /*num_cameras_per_rig=*/2,
      database.get(),
      &reconstruction);

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 5);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 5);
  EXPECT_EQ(reconstruction.NumRegFrames(), 5);
}

TEST(ApplyRigConfig, WithDifferingDatabaseAndReconstructionIds) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/5,
      /*num_cameras_per_rig=*/2,
      database.get(),
      &reconstruction);

  // Create a reconstruction with differing rig/camera/frame/image ids.
  Reconstruction differing_reconstruction;
  for (const auto& [_, camera] : reconstruction.Cameras()) {
    auto differing_camera = camera;
    differing_camera.camera_id = camera.camera_id + 1;
    differing_reconstruction.AddCamera(differing_camera);
  }
  for (const auto& [_, rig] : reconstruction.Rigs()) {
    Rig differing_rig;
    differing_rig.SetRigId(rig.RigId() + 1);
    differing_rig.AddRefSensor(
        sensor_t(rig.RefSensorId().type, rig.RefSensorId().id + 1));
    for (const auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
      differing_rig.AddSensor(sensor_t(sensor_id.type, sensor_id.id + 1),
                              sensor_from_rig);
    }
    differing_reconstruction.AddRig(differing_rig);
  }
  for (const auto& [_, frame] : reconstruction.Frames()) {
    auto differing_frame = frame;
    differing_frame.ResetRigPtr();
    differing_frame.SetFrameId(frame.FrameId() + 1);
    differing_frame.SetRigId(frame.RigId() + 1);
    differing_frame.ClearDataIds();
    for (auto& data_id : frame.DataIds()) {
      differing_frame.AddDataId(
          data_t(sensor_t(data_id.sensor_id.type, data_id.sensor_id.id + 1),
                 data_id.id + 1));
    }
    differing_reconstruction.AddFrame(differing_frame);
  }
  for (const auto& [_, image] : reconstruction.Images()) {
    auto differing_image = image;
    differing_image.ResetCameraPtr();
    differing_image.ResetFramePtr();
    differing_image.SetImageId(image.ImageId() + 1);
    differing_image.SetCameraId(image.CameraId() + 1);
    differing_image.SetFrameId(image.FrameId() + 1);
    differing_reconstruction.AddImage(differing_image);
  }

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";
  camera2.camera =
      Camera::CreateFromModelId(2, CameraModelId::kOpenCV, 2.0, 1024, 768);
  camera2.camera->source = CameraSource::USER;
  const Camera unchanged_camera = differing_reconstruction.Camera(2);

  ApplyRigConfig(configs, *database, &differing_reconstruction);
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 5);
  EXPECT_EQ(differing_reconstruction.NumRigs(), 1);
  EXPECT_EQ(differing_reconstruction.NumFrames(), 5);
  EXPECT_EQ(differing_reconstruction.NumRegFrames(), 5);
  EXPECT_EQ(differing_reconstruction.Camera(2), unchanged_camera);
  Camera expected_camera = *camera2.camera;
  expected_camera.camera_id = 3;
  EXPECT_EQ(differing_reconstruction.Camera(3), expected_camera);
  EXPECT_EQ(database->ReadCamera(2), camera2.camera);
}

class ApplyRigConfigSharedCamera
    : public ::testing::TestWithParam<std::tuple<bool, bool>> {};

TEST_P(ApplyRigConfigSharedCamera, PreservesIntrinsics) {
  const auto [left_explicit, left_first] = GetParam();
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  const auto make_camera = [](camera_t id, double focal) {
    return Camera::CreateFromModelId(
        id, CameraModelId::kSimplePinhole, focal, 64, 48);
  };

  for (const camera_t id : {1, 2, 3}) {
    database->WriteCamera(make_camera(id, 80), /*use_camera_id=*/true);
  }
  reconstruction.AddCameraWithTrivialRig(make_camera(10, 100));
  reconstruction.AddCameraWithTrivialRig(make_camera(20, 100));
  const auto add_image = [&](image_t id,
                             const char* name,
                             camera_t database_camera_id,
                             camera_t reconstruction_camera_id) {
    Image image;
    image.SetImageId(id);
    image.SetName(name);
    image.SetCameraId(database_camera_id);
    database->WriteImage(image, /*use_image_id=*/true);
    image.SetCameraId(reconstruction_camera_id);
    reconstruction.AddImageWithTrivialFrame(std::move(image), Rigid3d());
  };
  add_image(1, "ref_1", 1, 10);
  add_image(2, "ref_2", 1, 10);
  add_image(3, left_first ? "left_1" : "left_2", 2, 20);
  add_image(4, left_first ? "right_2" : "right_1", 3, 20);

  RigConfig config;
  config.cameras.resize(3);
  config.cameras[0].image_prefix = "ref_";
  config.cameras[0].ref_sensor = true;
  config.cameras[1].image_prefix = "left_";
  if (left_explicit) {
    config.cameras[1].camera = make_camera(2, 200);
  }
  config.cameras[2].image_prefix = "right_";
  config.cameras[2].camera = make_camera(3, 300);

  ApplyRigConfig({config}, *database, &reconstruction);
  EXPECT_DOUBLE_EQ(database->ReadCamera(2).FocalLength(),
                   left_explicit ? 200 : 100);
  EXPECT_DOUBLE_EQ(database->ReadCamera(3).FocalLength(), 300);
  EXPECT_DOUBLE_EQ(reconstruction.Camera(20).FocalLength(),
                   left_explicit ? 100 : 300);
}

INSTANTIATE_TEST_SUITE_P(,
                         ApplyRigConfigSharedCamera,
                         ::testing::Combine(::testing::Values(true, false),
                                            ::testing::Values(true, false)));

class ApplyRigConfigReusedDatabaseCamera
    : public ::testing::TestWithParam<std::tuple<bool, bool>> {};

TEST_P(ApplyRigConfigReusedDatabaseCamera, KeepsLastExplicitIntrinsics) {
  const auto [second_explicit, reverse_order] = GetParam();
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  for (const camera_t id : {1, 2}) {
    Camera camera = Camera::CreateFromModelId(
        id, CameraModelId::kSimplePinhole, 100, 64, 48);
    camera.source = CameraSource::USER;
    database->WriteCamera(camera, /*use_camera_id=*/true);
    reconstruction.AddCameraWithTrivialRig(std::move(camera));
  }
  image_t image_id = 0;
  for (const char* name : {"first_1", "second_1", "anchor_1"}) {
    Image image;
    image.SetImageId(++image_id);
    image.SetName(name);
    image.SetCameraId(image_id == 3 ? 2 : 1);
    database->WriteImage(image, /*use_image_id=*/true);
    reconstruction.AddImageWithTrivialFrame(std::move(image), Rigid3d());
  }

  std::vector<RigConfig> configs(2);
  auto& first = configs[0].cameras.emplace_back();
  first.ref_sensor = true;
  first.image_prefix = "first_";
  first.camera = reconstruction.Camera(1);
  first.camera->params[0] = 300;
  configs[1].cameras.resize(2);
  configs[1].cameras[0].ref_sensor = true;
  configs[1].cameras[0].image_prefix = "anchor_";
  auto& second = configs[1].cameras[1];
  second.image_prefix = "second_";
  if (second_explicit) {
    second.camera = reconstruction.Camera(1);
    second.camera->params[0] = 200;
  }
  if (reverse_order) {
    std::swap(configs[0], configs[1]);
  }

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(reconstruction.NumRegFrames(), 2);
  const double expected_focal = second_explicit && !reverse_order ? 200 : 300;
  EXPECT_DOUBLE_EQ(database->ReadCamera(1).FocalLength(), expected_focal);
  EXPECT_DOUBLE_EQ(reconstruction.Camera(1).FocalLength(), expected_focal);
}

INSTANTIATE_TEST_SUITE_P(,
                         ApplyRigConfigReusedDatabaseCamera,
                         ::testing::Values(std::make_tuple(false, false),
                                           std::make_tuple(true, false),
                                           std::make_tuple(true, true)));

TEST(ApplyRigConfig, WithPartialReconstruction) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/5,
      /*num_cameras_per_rig=*/2,
      database.get(),
      &reconstruction);

  // Trivial frames 1-5 hold the camera0_ images and 6-10 the camera1_ images.
  reconstruction.DeRegisterFrame(1);
  reconstruction.DeRegisterFrame(6);
  // De-register only one image in the frame.
  // The other image allows us to register the frame.
  reconstruction.DeRegisterFrame(7);

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 5);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 5);
  EXPECT_EQ(reconstruction.NumRegFrames(), 4);
}

TEST(ApplyRigConfig, WithoutReconstruction) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  CreateTestData(
      /*num_frames=*/5,
      /*num_cameras_per_rig=*/2,
      database.get(),
      &reconstruction);

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";
  camera2.camera =
      Camera::CreateFromModelId(2, CameraModelId::kOpenCV, 2.0, 1024, 768);
  camera2.cam_from_rig =
      Rigid3d(RandomEigenQuaterniond(), RandomEigenVectord<3>());

  ApplyRigConfig(configs, *database);
  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumFrames(), 5);
  const auto [sensor_id2, sensor2_from_rig] =
      *database->ReadAllRigs().at(0).NonRefSensors().begin();
  EXPECT_EQ(sensor2_from_rig.value().rotation().coeffs(),
            camera2.cam_from_rig.value().rotation().coeffs());
  EXPECT_EQ(sensor2_from_rig.value().translation(),
            camera2.cam_from_rig.value().translation());
  EXPECT_EQ(database->ReadCamera(sensor_id2.id), camera2.camera);
}

TEST(ApplyRigConfig, RejectsCameraSharedBetweenSensors) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 4;
  SynthesizeDataset(options, &reconstruction, database.get());

  // Split the images of the single camera between two rig sensors, as happens
  // when images of identical cameras were extracted into a shared camera.
  int image_idx = 0;
  for (auto& image : database->ReadAllImages()) {
    image.SetName("camera" + std::to_string(image_idx % 2) + "_frame" +
                  std::to_string(image_idx / 2));
    database->UpdateImage(image);
    ++image_idx;
  }

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera0_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera1_";

  try {
    ApplyRigConfig(configs, *database);
    ADD_FAILURE() << "Expected ApplyRigConfig to throw";
  } catch (const std::exception& e) {
    EXPECT_THAT(e.what(), testing::HasSubstr("share camera"));
  }
}

TEST(ApplyRigConfig, WithUnconfiguredSingleAndConfiguredMultiCameraRigs) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = 3;
  options.num_frames_per_rig = 5;
  SynthesizeDataset(options, &reconstruction, database.get());

  options.num_rigs = 1;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 3;
  SynthesizeDataset(options, &reconstruction, database.get());

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera000001_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera000002_";

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(database->NumRigs(), 3);
  EXPECT_EQ(database->NumFrames(), 13);
  EXPECT_EQ(reconstruction.NumRigs(), 3);
  EXPECT_EQ(reconstruction.NumFrames(), 13);
  EXPECT_EQ(reconstruction.NumRegFrames(), 13);

  int num_non_trivial_rigs = 0;
  for (const auto& rig : database->ReadAllRigs()) {
    num_non_trivial_rigs += rig.NumSensors() > 1;
  }
  EXPECT_EQ(num_non_trivial_rigs, 1);

  int num_non_trivial_frames = 0;
  for (const auto& rig : database->ReadAllFrames()) {
    num_non_trivial_frames += rig.NumDataIds() > 1;
  }
  EXPECT_EQ(num_non_trivial_frames, 5);
}

TEST(ApplyRigConfig, PrefersRefSensorForFramePoses) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  Reconstruction reconstruction;
  SyntheticDatasetOptions options;
  options.num_rigs = 2;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 5;
  SynthesizeDataset(options, &reconstruction, database.get());

  // Record reference-sensor image poses before conversion. The two images
  // grouped into each new frame have independent (inconsistent) poses, since
  // they come from different trivial rigs.
  NodeHashMap<std::string, Rigid3d> ref_name_to_cam_from_world;
  for (const auto& [_, image] : reconstruction.Images()) {
    if (image.CameraId() == 1) {
      ref_name_to_cam_from_world.emplace(image.Name(), image.CamFromWorld());
    }
  }
  EXPECT_EQ(ref_name_to_cam_from_world.size(), 5);

  std::vector<RigConfig> configs;
  auto& config = configs.emplace_back();
  auto& camera1 = config.cameras.emplace_back();
  camera1.image_prefix = "camera000001_";
  camera1.ref_sensor = true;
  auto& camera2 = config.cameras.emplace_back();
  camera2.image_prefix = "camera000002_";

  ApplyRigConfig(configs, *database, &reconstruction);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 5);

  // Converted frame poses must match the reference-sensor images, not an
  // arbitrary (e.g. last-visited) image in the frame.
  for (const auto& [_, image] : reconstruction.Images()) {
    if (image.CameraId() != 1) {
      continue;
    }
    const Rigid3d& expected = ref_name_to_cam_from_world.at(image.Name());
    EXPECT_THAT(image.CamFromWorld(),
                Rigid3dNear(expected, /*rtol=*/1e-6, /*ttol=*/1e-6));
  }
}

}  // namespace
}  // namespace colmap
