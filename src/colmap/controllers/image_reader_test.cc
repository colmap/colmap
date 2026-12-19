// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/image_reader.h"

#include "colmap/scene/database_sqlite.h"
#include "colmap/sensor/models.h"
#include "colmap/util/file.h"
#include "colmap/util/hash_containers.h"
#include "colmap/util/testing.h"

#include <fstream>
#include <tuple>

#include <gtest/gtest.h>

namespace colmap {
namespace {

Bitmap CreateTestBitmap(bool as_rgb) {
  Bitmap bitmap(1, 3, as_rgb);
  bitmap.SetPixel(0, 0, BitmapColor<uint8_t>(1));
  bitmap.SetPixel(1, 0, BitmapColor<uint8_t>(2));
  bitmap.SetPixel(2, 0, BitmapColor<uint8_t>(3));
  return bitmap;
}

class ParameterizedImageReaderTests
    : public ::testing::TestWithParam<std::tuple</*num_images=*/int,
                                                 /*with_masks=*/bool,
                                                 /*with_existing_images=*/bool,
                                                 /*as_rgb=*/bool,
                                                 /*extension=*/std::string>> {};

TEST_P(ParameterizedImageReaderTests, Nominal) {
  const auto [kNumImages, kWithMasks, kWithExistingImages, kAsRGB, kExtension] =
      GetParam();

  auto database = Database::Open(kInMemorySqliteDatabasePath);

  const auto test_dir = CreateTestDir();
  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.as_rgb = kAsRGB;
  CreateDirIfNotExists(options.image_path);
  if (kWithMasks) {
    options.mask_path = test_dir / "masks";
    CreateDirIfNotExists(options.mask_path);
  }
  const Bitmap test_bitmap = CreateTestBitmap(kAsRGB);
  for (int i = 0; i < kNumImages; ++i) {
    const std::string stem = std::to_string(i);
    const std::string image_name = stem + kExtension;
    test_bitmap.Write(options.image_path / image_name);
    if (kWithMasks) {
      if (i == 0) {
        // append .png to image_name
        test_bitmap.Write(options.mask_path / (image_name + ".png"));
      } else {
        // replace mask extension by .png
        test_bitmap.Write(options.mask_path / (stem + ".png"));
      }
    }
    if (kWithExistingImages) {
      Image image;
      image.SetName(image_name);
      image.SetCameraId(database->WriteCamera(
          Camera::CreateFromModelName(i + 1,
                                      options.camera_model,
                                      /*focal_length=*/1,
                                      test_bitmap.Width(),
                                      test_bitmap.Height())));
      image.SetImageId(database->WriteImage(image));
      database->WriteKeypoints(image.ImageId(), FeatureKeypoints());
      database->WriteDescriptors(image.ImageId(), FeatureDescriptors());
      Rig rig;
      rig.AddRefSensor(sensor_t(SensorType::CAMERA, image.CameraId()));
      database->WriteRig(rig);
    }
  }

  ImageReader image_reader(options, database.get());
  EXPECT_EQ(image_reader.NumImages(), kNumImages);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;
  for (int i = 0; i < kNumImages; ++i) {
    EXPECT_EQ(image_reader.NextIndex(), i);
    const auto status =
        image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
    if (kWithExistingImages) {
      EXPECT_EQ(status, ImageReader::Status::IMAGE_EXISTS);
      continue;
    }
    ASSERT_EQ(status, ImageReader::Status::SUCCESS);
    EXPECT_EQ(rig.RigId(), i + 1);
    EXPECT_EQ(camera.camera_id, i + 1);
    EXPECT_EQ(camera.ModelName(), options.camera_model);
    EXPECT_EQ(camera.width, test_bitmap.Width());
    EXPECT_EQ(camera.height, test_bitmap.Height());
    EXPECT_EQ(image.Name(), std::to_string(i) + kExtension);
    EXPECT_EQ(bitmap.IsRGB(), kAsRGB);
    EXPECT_EQ(bitmap.RowMajorData(), test_bitmap.RowMajorData());
    if (kWithExistingImages) {
      EXPECT_EQ(database->NumRigs(), kNumImages);
      EXPECT_EQ(database->NumCameras(), kNumImages);
    } else {
      EXPECT_EQ(database->NumRigs(), i + 1);
      EXPECT_EQ(database->NumCameras(), i + 1);
    }
  }

  EXPECT_THROW(
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
      std::invalid_argument);
  EXPECT_EQ(database->NumRigs(), kNumImages);
  EXPECT_EQ(database->NumCameras(), kNumImages);
}

INSTANTIATE_TEST_SUITE_P(
    ImageReaderTests,
    ParameterizedImageReaderTests,
    ::testing::Values(std::make_tuple(/*num_images=*/0,
                                      /*with_masks=*/false,
                                      /*with_existing_images=*/true,
                                      /*as_rgb=*/true,
                                      /*extension=*/".png"),
                      std::make_tuple(/*num_images=*/5,
                                      /*with_masks=*/false,
                                      /*with_existing_images=*/false,
                                      /*as_rgb=*/true,
                                      /*extension=*/".png"),
                      std::make_tuple(/*num_images=*/5,
                                      /*with_masks=*/true,
                                      /*with_existing_images=*/false,
                                      /*as_rgb=*/true,
                                      /*extension=*/".png"),
                      std::make_tuple(/*num_images=*/5,
                                      /*with_masks=*/true,
                                      /*with_existing_images=*/false,
                                      /*as_rgb=*/true,
                                      /*extension=*/".bmp"),
                      std::make_tuple(/*num_images=*/5,
                                      /*with_masks=*/true,
                                      /*with_existing_images=*/false,
                                      /*as_rgb=*/false,
                                      /*extension=*/".png"),
                      std::make_tuple(/*num_images=*/5,
                                      /*with_masks=*/false,
                                      /*with_existing_images=*/true,
                                      /*as_rgb=*/true,
                                      /*extension=*/".png")));

TEST(ImageReaderTest, SingleCamera) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.single_camera = true;
  CreateDirIfNotExists(options.image_path);

  // Create 3 test images with same dimensions
  Bitmap test_bitmap(10, 20, true);
  test_bitmap.Write(options.image_path / "0.png");
  test_bitmap.Write(options.image_path / "1.png");
  test_bitmap.Write(options.image_path / "2.png");

  ImageReader image_reader(options, database.get());
  EXPECT_EQ(image_reader.NumImages(), 3);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  for (int i = 0; i < 3; ++i) {
    const auto status =
        image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
    ASSERT_EQ(status, ImageReader::Status::SUCCESS);
  }

  EXPECT_EQ(database->NumRigs(), 1);
  EXPECT_EQ(database->NumCameras(), 1);
}

TEST(ImageReaderTest, SingleCameraDimensionError) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.single_camera = true;
  CreateDirIfNotExists(options.image_path);

  // Create images with different dimensions
  Bitmap bitmap1(10, 20, true);
  Bitmap bitmap2(30, 40, true);
  bitmap1.Write(options.image_path / "0.png");
  bitmap2.Write(options.image_path / "1.png");

  ImageReader image_reader(options, database.get());

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  // First image succeeds
  auto status =
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
  ASSERT_EQ(status, ImageReader::Status::SUCCESS);

  // Second image fails due to dimension mismatch
  status =
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
  EXPECT_EQ(status, ImageReader::Status::CAMERA_SINGLE_DIM_ERROR);
}

TEST(ImageReaderTest, SingleCameraPerFolder) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.single_camera_per_folder = true;
  CreateDirIfNotExists(options.image_path);
  CreateDirIfNotExists(options.image_path / "folder1");
  CreateDirIfNotExists(options.image_path / "folder2");

  // Create 2 images in each folder
  Bitmap test_bitmap(10, 20, true);
  test_bitmap.Write(options.image_path / "folder1" / "0.png");
  test_bitmap.Write(options.image_path / "folder1" / "1.png");
  test_bitmap.Write(options.image_path / "folder2" / "0.png");
  test_bitmap.Write(options.image_path / "folder2" / "1.png");

  ImageReader image_reader(options, database.get());
  EXPECT_EQ(image_reader.NumImages(), 4);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  NodeHashMap<std::string, camera_t> folder_cameras;
  for (int i = 0; i < 4; ++i) {
    const auto status =
        image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
    ASSERT_EQ(status, ImageReader::Status::SUCCESS);
    const std::string folder = GetParentDir(image.Name()).string();
    if (folder_cameras.count(folder) == 0) {
      folder_cameras[folder] = camera.camera_id;
    } else {
      EXPECT_EQ(camera.camera_id, folder_cameras[folder]);
    }
  }

  // Should have 2 cameras (one per folder)
  EXPECT_EQ(database->NumCameras(), 2);
}

TEST(ImageReaderTest, SingleCameraPerImage) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.single_camera_per_image = true;
  CreateDirIfNotExists(options.image_path);

  // Create 3 images with same dimensions
  Bitmap test_bitmap(10, 20, true);
  test_bitmap.Write(options.image_path / "0.png");
  test_bitmap.Write(options.image_path / "1.png");
  test_bitmap.Write(options.image_path / "2.png");

  ImageReader image_reader(options, database.get());

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  for (int i = 0; i < 3; ++i) {
    const auto status =
        image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
    ASSERT_EQ(status, ImageReader::Status::SUCCESS);
    EXPECT_EQ(camera.camera_id, i + 1);  // Each image gets its own camera
  }

  // Should have 3 cameras (one per image)
  EXPECT_EQ(database->NumCameras(), 3);
}

TEST(ImageReaderTest, ExistingCameraId) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  // Create an existing camera in the database
  Camera existing_camera;
  existing_camera.model_id = CameraModelNameToId("SIMPLE_RADIAL");
  existing_camera.width = 10;
  existing_camera.height = 20;
  existing_camera.params = {1.0, 5.0, 10.0, 0.0};
  existing_camera.camera_id = database->WriteCamera(existing_camera);
  Rig existing_rig;
  existing_rig.AddRefSensor(existing_camera.SensorId());
  database->WriteRig(existing_rig);

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.existing_camera_id = existing_camera.camera_id;
  CreateDirIfNotExists(options.image_path);

  Bitmap test_bitmap(10, 20, true);
  test_bitmap.Write(options.image_path / "0.png");
  test_bitmap.Write(options.image_path / "1.png");

  ImageReader image_reader(options, database.get());

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  for (int i = 0; i < 2; ++i) {
    const auto status =
        image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
    ASSERT_EQ(status, ImageReader::Status::SUCCESS);
    EXPECT_EQ(camera.camera_id, existing_camera.camera_id);
    EXPECT_EQ(camera.params, existing_camera.params);
  }

  // No new cameras created
  EXPECT_EQ(database->NumCameras(), 1);
}

TEST(ImageReaderTest, ManualCameraParams) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.camera_model = "PINHOLE";
  options.camera_params = "500.0, 500.0, 320.0, 240.0";
  CreateDirIfNotExists(options.image_path);

  Bitmap test_bitmap(640, 480, true);
  test_bitmap.Write(options.image_path / "test.png");

  ImageReader image_reader(options, database.get());

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  const auto status =
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
  ASSERT_EQ(status, ImageReader::Status::SUCCESS);
  EXPECT_EQ(camera.model_id, PinholeCameraModel::model_id);
  EXPECT_EQ(camera.params[0], 500.0);
  EXPECT_EQ(camera.params[1], 500.0);
  EXPECT_EQ(camera.params[2], 320.0);
  EXPECT_EQ(camera.params[3], 240.0);
  EXPECT_TRUE(camera.HasPriorFocalLength());
  EXPECT_EQ(camera.source, CameraSource::USER);
}

TEST(ImageReaderTest, ExplicitImageNames) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  CreateDirIfNotExists(options.image_path);

  // Create 5 images
  Bitmap test_bitmap(10, 20, true);
  for (int i = 0; i < 5; ++i) {
    test_bitmap.Write(options.image_path / (std::to_string(i) + ".png"));
  }

  // Only select a subset of images
  options.image_names = {"1.png", "3.png"};

  ImageReader image_reader(options, database.get());
  EXPECT_EQ(image_reader.NumImages(), 2);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  auto status =
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
  ASSERT_EQ(status, ImageReader::Status::SUCCESS);
  EXPECT_EQ(image.Name(), "1.png");

  status =
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
  ASSERT_EQ(status, ImageReader::Status::SUCCESS);
  EXPECT_EQ(image.Name(), "3.png");
}

TEST(ImageReaderTest, BitmapError) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  CreateDirIfNotExists(options.image_path);

  // Create a file that is not a valid image
  std::ofstream file(options.image_path / "invalid.png");
  file << "not an image";
  file.close();

  ImageReader image_reader(options, database.get());

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  const auto status =
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
  EXPECT_EQ(status, ImageReader::Status::BITMAP_ERROR);
}

TEST(ImageReaderTest, MaskErrorMissing) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.mask_path = test_dir / "masks";
  CreateDirIfNotExists(options.image_path);
  CreateDirIfNotExists(options.mask_path);

  Bitmap test_bitmap(10, 20, true);
  test_bitmap.Write(options.image_path / "test.png");
  // Don't create mask file

  ImageReader image_reader(options, database.get());

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  const auto status =
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
  EXPECT_EQ(status, ImageReader::Status::MASK_ERROR);
}

TEST(ImageReaderTest, MaskErrorInvalid) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.mask_path = test_dir / "masks";
  CreateDirIfNotExists(options.image_path);
  CreateDirIfNotExists(options.mask_path);

  Bitmap test_bitmap(10, 20, true);
  test_bitmap.Write(options.image_path / "test.png");

  // Create invalid mask file
  std::ofstream file(options.mask_path / "test.png.png");
  file << "not an image";
  file.close();

  ImageReader image_reader(options, database.get());

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  const auto status =
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask);
  EXPECT_EQ(status, ImageReader::Status::MASK_ERROR);
}

TEST(ImageReaderTest, SingleCameraPerFolderNested) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.single_camera_per_folder = true;
  CreateDirIfNotExists(options.image_path / "orbit" / "detail",
                       /*recursive=*/true);

  // Sorted order visits orbit/a.png, orbit/detail/m.png, orbit/z.png.
  Bitmap parent_bitmap(80, 60, /*as_rgb=*/true);
  Bitmap child_bitmap(120, 90, /*as_rgb=*/true);
  parent_bitmap.Write(options.image_path / "orbit" / "a.png");
  child_bitmap.Write(options.image_path / "orbit" / "detail" / "m.png");
  parent_bitmap.Write(options.image_path / "orbit" / "z.png");
  child_bitmap.Write(options.image_path / "orbit" / "zz_bad_dim.png");

  ImageReader image_reader(options, database.get());
  ASSERT_EQ(image_reader.NumImages(), 4);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;
  FlatHashMap<std::string, camera_t> cam_by_name;

  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(
        image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    cam_by_name[image.Name()] = camera.camera_id;
  }
  EXPECT_EQ(database->NumCameras(), 2);
  EXPECT_EQ(cam_by_name["orbit/a.png"], cam_by_name["orbit/z.png"]);
  EXPECT_NE(cam_by_name["orbit/a.png"], cam_by_name["orbit/detail/m.png"]);

  // A parent-folder image with mismatched dimensions must fail even after
  // visiting a nested folder with those dimensions.
  EXPECT_EQ(
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
      ImageReader::Status::CAMERA_SINGLE_DIM_ERROR);
}

TEST(ImageReaderTest, ExistingCameraIdAfterReprocessingExistingImage) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(image_path);

  Bitmap test_bitmap(10, 20, /*as_rgb=*/true);
  test_bitmap.Write(image_path / "b.png");
  test_bitmap.Write(image_path / "c.png");

  const camera_t cam1_id = database->WriteCamera(Camera::CreateFromModelName(
      kInvalidCameraId, "SIMPLE_RADIAL", /*focal_length=*/50.0, 10, 20));
  const camera_t cam2_id = database->WriteCamera(Camera::CreateFromModelName(
      kInvalidCameraId, "SIMPLE_RADIAL", /*focal_length=*/30.0, 10, 20));

  // b.png exists in the database with cam2_id, but has no features yet.
  Image image_b;
  image_b.SetName("b.png");
  image_b.SetCameraId(cam2_id);
  database->WriteImage(image_b);

  ImageReaderOptions options;
  options.image_path = image_path;
  options.image_names = {"b.png", "c.png"};
  options.existing_camera_id = cam1_id;

  ImageReader image_reader(options, database.get());
  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  // b.png keeps its existing camera.
  ASSERT_EQ(
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
      ImageReader::Status::SUCCESS);
  EXPECT_EQ(image.Name(), "b.png");
  EXPECT_EQ(camera.camera_id, cam2_id);

  // c.png is new and must use existing_camera_id (cam1_id), not cam2_id.
  ASSERT_EQ(
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
      ImageReader::Status::SUCCESS);
  EXPECT_EQ(image.Name(), "c.png");
  EXPECT_EQ(camera.camera_id, cam1_id);
  EXPECT_EQ(image.CameraId(), cam1_id);
  EXPECT_EQ(database->NumCameras(), 2);
}

TEST(ImageReaderTest, ExistingCameraIdDimensionError) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  const camera_t existing_camera_id =
      database->WriteCamera(Camera::CreateFromModelName(
          kInvalidCameraId, "SIMPLE_RADIAL", /*focal_length=*/10.0, 10, 20));

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.existing_camera_id = existing_camera_id;
  CreateDirIfNotExists(options.image_path);

  Bitmap wrong_size(30, 40, /*as_rgb=*/true);
  wrong_size.Write(options.image_path / "0.png");

  ImageReader image_reader(options, database.get());
  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;
  EXPECT_EQ(
      image_reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
      ImageReader::Status::CAMERA_SINGLE_DIM_ERROR);
}

TEST(ImageReaderTest, ResumePopulatesCameraGroup) {
  enum class Mode { kSingle, kPerFolder, kAutoExif };
  for (const Mode mode : {Mode::kSingle, Mode::kPerFolder, Mode::kAutoExif}) {
    SCOPED_TRACE(static_cast<int>(mode));
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    const auto test_dir =
        CreateTestDir() / ("mode_" + std::to_string(static_cast<int>(mode)));

    ImageReaderOptions options;
    options.image_path = test_dir / "images";
    if (mode == Mode::kSingle) {
      options.single_camera = true;
    } else if (mode == Mode::kPerFolder) {
      options.single_camera_per_folder = true;
    }
    const auto folder = (mode == Mode::kPerFolder)
                            ? (options.image_path / "cam0")
                            : options.image_path;
    CreateDirIfNotExists(folder, /*recursive=*/true);

    Bitmap src(16, 12, /*as_rgb=*/true);
    if (mode == Mode::kAutoExif) {
      src.SetMetaData("Make", "Canon");
      src.SetMetaData("Model", "EOS 5D");
      const int focal_35mm = 35;
      src.SetMetaData("Exif:FocalLengthIn35mmFilm", "int", &focal_35mm);
    }
    const std::string ext = (mode == Mode::kAutoExif) ? ".jpg" : ".png";
    ASSERT_TRUE(src.Write(folder / ("0" + ext)));

    camera_t initial_camera_id = kInvalidCameraId;
    {
      ImageReader reader(options, database.get());
      Rig rig;
      Camera camera;
      Image image;
      PosePrior pose_prior;
      Bitmap bitmap;
      Bitmap mask;
      ASSERT_EQ(reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
                ImageReader::Status::SUCCESS);
      initial_camera_id = camera.camera_id;
      const image_t image_id = database->WriteImage(image);
      database->WriteKeypoints(image_id, FeatureKeypoints(1));
      database->WriteDescriptors(
          image_id,
          FeatureDescriptors(FeatureExtractorType::SIFT,
                             FeatureDescriptorsData::Zero(1, 128)));
    }

    ASSERT_TRUE(src.Write(folder / ("1" + ext)));
    {
      ImageReader reader(options, database.get());
      Rig rig;
      Camera camera;
      Image image;
      PosePrior pose_prior;
      Bitmap bitmap;
      Bitmap mask;
      ASSERT_EQ(reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
                ImageReader::Status::IMAGE_EXISTS);
      ASSERT_EQ(reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
                ImageReader::Status::SUCCESS);
      EXPECT_EQ(camera.camera_id, initial_camera_id);
    }
    EXPECT_EQ(database->NumCameras(), 1);
  }
}

TEST(ImageReaderTest, ReprocessingGroupDimensionConflict) {
  for (const bool per_folder : {false, true}) {
    SCOPED_TRACE(per_folder);
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    const auto test_dir =
        CreateTestDir() / (per_folder ? "per_folder" : "single");

    ImageReaderOptions options;
    options.image_path = test_dir / "images";
    if (per_folder) {
      options.single_camera_per_folder = true;
    } else {
      options.single_camera = true;
    }
    const auto folder =
        per_folder ? (options.image_path / "cam0") : options.image_path;
    const std::string prefix = per_folder ? "cam0/" : "";
    CreateDirIfNotExists(folder, /*recursive=*/true);

    // 0.png establishes the group camera with dimensions 16x12.
    Bitmap bitmap_a(16, 12, /*as_rgb=*/true);
    ASSERT_TRUE(bitmap_a.Write(folder / "0.png"));

    // 1.png already exists in the DB (without features) with a different
    // camera of dimensions 24x18.
    Bitmap bitmap_b(24, 18, /*as_rgb=*/true);
    ASSERT_TRUE(bitmap_b.Write(folder / "1.png"));
    const camera_t cam_b_id = database->WriteCamera(Camera::CreateFromModelName(
        kInvalidCameraId, "SIMPLE_RADIAL", /*focal_length=*/30.0, 24, 18));
    Image image_b;
    image_b.SetName(prefix + "1.png");
    image_b.SetCameraId(cam_b_id);
    database->WriteImage(image_b);

    ImageReader reader(options, database.get());
    Rig rig;
    Camera camera;
    Image image;
    PosePrior pose_prior;
    Bitmap bitmap;
    Bitmap mask;
    ASSERT_EQ(reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
              ImageReader::Status::SUCCESS);
    EXPECT_EQ(reader.Next(&rig, &camera, &image, &pose_prior, &bitmap, &mask),
              ImageReader::Status::CAMERA_SINGLE_DIM_ERROR);
  }
}

}  // namespace
}  // namespace colmap
