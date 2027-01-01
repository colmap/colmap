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

ImageReader::Status ReadNext(ImageReader& image_reader,
                             Rig* rig,
                             Camera* camera,
                             Image* image,
                             PosePrior* pose_prior,
                             Bitmap* bitmap,
                             Bitmap* mask) {
  return image_reader.Next(image_reader.Read(image_reader.NextIndex(),
                                             /*max_image_size=*/-1,
                                             /*read_mask=*/mask != nullptr),
                           rig,
                           camera,
                           image,
                           pose_prior,
                           bitmap,
                           mask);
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
    const auto status = ReadNext(
        image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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
      ReadNext(
          image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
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
  options.camera_mode = CameraMode::SINGLE;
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
    const auto status = ReadNext(
        image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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
  options.camera_mode = CameraMode::SINGLE;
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
  auto status = ReadNext(
      image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
  ASSERT_EQ(status, ImageReader::Status::SUCCESS);

  // Second image fails due to dimension mismatch
  status = ReadNext(
      image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
  EXPECT_EQ(status, ImageReader::Status::CAMERA_SINGLE_DIM_ERROR);
}

TEST(ImageReaderTest, SingleCameraPerFolder) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.camera_mode = CameraMode::PER_FOLDER;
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
    const auto status = ReadNext(
        image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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
  options.camera_mode = CameraMode::PER_IMAGE;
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
    const auto status = ReadNext(
        image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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
    const auto status = ReadNext(
        image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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

  const auto status = ReadNext(
      image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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

  // Only select a subset of images (including unsorted duplicates to verify
  // sorting and deduplication).
  options.image_names = {"3.png", "1.png", "1.png"};

  ImageReader image_reader(options, database.get());
  EXPECT_EQ(image_reader.NumImages(), 2);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  auto status = ReadNext(
      image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
  ASSERT_EQ(status, ImageReader::Status::SUCCESS);
  EXPECT_EQ(image.Name(), "1.png");

  status = ReadNext(
      image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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

  const auto status = ReadNext(
      image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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

  const auto status = ReadNext(
      image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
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

  const auto status = ReadNext(
      image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask);
  EXPECT_EQ(status, ImageReader::Status::MASK_ERROR);
}

TEST(ImageReaderTest, SingleCameraPerFolderNested) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.camera_mode = CameraMode::PER_FOLDER;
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
        ReadNext(
            image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    cam_by_name[image.Name()] = camera.camera_id;
  }
  EXPECT_EQ(database->NumCameras(), 2);
  EXPECT_EQ(cam_by_name["orbit/a.png"], cam_by_name["orbit/z.png"]);
  EXPECT_NE(cam_by_name["orbit/a.png"], cam_by_name["orbit/detail/m.png"]);

  // A parent-folder image with mismatched dimensions must fail even after
  // visiting a nested folder with those dimensions.
  EXPECT_EQ(
      ReadNext(
          image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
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
      ReadNext(
          image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
      ImageReader::Status::SUCCESS);
  EXPECT_EQ(image.Name(), "b.png");
  EXPECT_EQ(camera.camera_id, cam2_id);

  // c.png is new and must use existing_camera_id (cam1_id), not cam2_id.
  ASSERT_EQ(
      ReadNext(
          image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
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
      ReadNext(
          image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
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
      options.camera_mode = CameraMode::SINGLE;
    } else if (mode == Mode::kPerFolder) {
      options.camera_mode = CameraMode::PER_FOLDER;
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
      ASSERT_EQ(
          ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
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
      ASSERT_EQ(
          ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
          ImageReader::Status::IMAGE_EXISTS);
      ASSERT_EQ(
          ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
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
    options.camera_mode =
        per_folder ? CameraMode::PER_FOLDER : CameraMode::SINGLE;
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
    ASSERT_EQ(
        ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    EXPECT_EQ(
        ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::CAMERA_SINGLE_DIM_ERROR);
  }
}

TEST(ImageReaderTest, SingleCameraPerResolution) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.camera_mode = CameraMode::PER_RESOLUTION;
  CreateDirIfNotExists(options.image_path);

  // Interleaved EXIF-less resolutions so reuse cannot depend on adjacent order.
  Bitmap bitmap_a(10, 20, /*as_rgb=*/true);
  Bitmap bitmap_b(30, 40, /*as_rgb=*/true);
  bitmap_a.Write(options.image_path / "0.png");
  bitmap_b.Write(options.image_path / "1.png");
  bitmap_a.Write(options.image_path / "2.png");
  bitmap_b.Write(options.image_path / "3.png");

  ImageReader image_reader(options, database.get());
  ASSERT_EQ(image_reader.NumImages(), 4);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;
  FlatHashMap<std::string, std::pair<camera_t, rig_t>> seen;
  for (int i = 0; i < 4; ++i) {
    ASSERT_EQ(
        ReadNext(
            image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    seen[image.Name()] = {camera.camera_id, rig.RigId()};
  }

  EXPECT_EQ(database->NumCameras(), 2);
  EXPECT_EQ(database->NumRigs(), 2);
  EXPECT_EQ(seen["0.png"], seen["2.png"]);
  EXPECT_EQ(seen["1.png"], seen["3.png"]);
  EXPECT_NE(seen["0.png"].first, seen["1.png"].first);
}

TEST(ImageReaderTest, SingleCameraPerResolutionRespectsExif) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.camera_mode = CameraMode::PER_RESOLUTION;
  CreateDirIfNotExists(options.image_path);

  // All images share the exact same resolution (20x16), but differ in EXIF:
  // - 0.png, 1.png: no EXIF -> grouped together
  // - 2.jpg, 3.jpg: full EXIF (Canon EOS 5D, 35mm in 35mm equiv; 3.jpg also
  //   sets a physical FocalLength) -> grouped together (matching AUTO), never
  //   merged with EXIF-less images
  // - 4.jpg: full EXIF (Canon EOS 5D, 85mm) -> separate camera
  // - 5.jpg, 6.jpg: partial EXIF (Make/Model missing, 50mm) -> grouped together
  // - 7.jpg, 8.jpg: partial EXIF (Canon EOS 5D, focal missing) -> grouped
  //   together, separate from EXIF-less
  Bitmap no_exif(20, 16, /*as_rgb=*/true);
  ASSERT_TRUE(no_exif.Write(options.image_path / "0.png"));
  ASSERT_TRUE(no_exif.Write(options.image_path / "1.png"));

  Bitmap exif_35mm(20, 16, /*as_rgb=*/true);
  exif_35mm.SetMetaData("Make", "Canon");
  exif_35mm.SetMetaData("Model", "EOS 5D");
  const int focal_35 = 35;
  exif_35mm.SetMetaData("Exif:FocalLengthIn35mmFilm", "int", &focal_35);
  ASSERT_TRUE(exif_35mm.Write(options.image_path / "2.jpg"));
  const float phys_focal_22 = 22.f;
  exif_35mm.SetMetaData("Exif:FocalLength", "float", &phys_focal_22);
  ASSERT_TRUE(exif_35mm.Write(options.image_path / "3.jpg"));

  Bitmap exif_85mm(20, 16, /*as_rgb=*/true);
  exif_85mm.SetMetaData("Make", "Canon");
  exif_85mm.SetMetaData("Model", "EOS 5D");
  const int focal_85 = 85;
  exif_85mm.SetMetaData("Exif:FocalLengthIn35mmFilm", "int", &focal_85);
  ASSERT_TRUE(exif_85mm.Write(options.image_path / "4.jpg"));

  Bitmap focal_only(20, 16, /*as_rgb=*/true);
  const int focal_50 = 50;
  focal_only.SetMetaData("Exif:FocalLengthIn35mmFilm", "int", &focal_50);
  ASSERT_TRUE(focal_only.Write(options.image_path / "5.jpg"));
  ASSERT_TRUE(focal_only.Write(options.image_path / "6.jpg"));

  Bitmap make_model_only(20, 16, /*as_rgb=*/true);
  make_model_only.SetMetaData("Make", "Canon");
  make_model_only.SetMetaData("Model", "EOS 5D");
  ASSERT_TRUE(make_model_only.Write(options.image_path / "7.jpg"));
  ASSERT_TRUE(make_model_only.Write(options.image_path / "8.jpg"));

  ImageReader image_reader(options, database.get());
  ASSERT_EQ(image_reader.NumImages(), 9);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;
  FlatHashMap<std::string, camera_t> cam_by_name;
  for (int i = 0; i < 9; ++i) {
    ASSERT_EQ(
        ReadNext(
            image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    cam_by_name[image.Name()] = camera.camera_id;
  }

  EXPECT_EQ(database->NumCameras(), 5);
  EXPECT_EQ(cam_by_name["0.png"], cam_by_name["1.png"]);
  EXPECT_EQ(cam_by_name["2.jpg"], cam_by_name["3.jpg"]);
  EXPECT_EQ(cam_by_name["5.jpg"], cam_by_name["6.jpg"]);
  EXPECT_EQ(cam_by_name["7.jpg"], cam_by_name["8.jpg"]);
  const FlatHashSet<camera_t> distinct_cams = {cam_by_name["0.png"],
                                               cam_by_name["2.jpg"],
                                               cam_by_name["4.jpg"],
                                               cam_by_name["5.jpg"],
                                               cam_by_name["7.jpg"]};
  EXPECT_EQ(distinct_cams.size(), 5);
}

TEST(ImageReaderTest, SingleCameraPerFolderAndResolution) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.camera_mode = CameraMode::PER_FOLDER_AND_RESOLUTION;
  CreateDirIfNotExists(options.image_path / "folder1", /*recursive=*/true);
  CreateDirIfNotExists(options.image_path / "folder2", /*recursive=*/true);

  Bitmap bitmap_a(10, 20, /*as_rgb=*/true);
  Bitmap bitmap_b(30, 40, /*as_rgb=*/true);
  bitmap_a.Write(options.image_path / "folder1" / "0.png");
  bitmap_b.Write(options.image_path / "folder1" / "1.png");
  bitmap_a.Write(options.image_path / "folder1" / "2.png");
  bitmap_a.Write(options.image_path / "folder2" / "0.png");
  bitmap_a.Write(options.image_path / "folder2" / "1.png");

  ImageReader image_reader(options, database.get());
  ASSERT_EQ(image_reader.NumImages(), 5);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;
  FlatHashMap<std::string, camera_t> cam_by_name;
  for (int i = 0; i < 5; ++i) {
    ASSERT_EQ(
        ReadNext(
            image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    cam_by_name[image.Name()] = camera.camera_id;
  }

  // folder1 has 2 resolutions, folder2 has 1 resolution -> 3 cameras total.
  EXPECT_EQ(database->NumCameras(), 3);
  EXPECT_EQ(cam_by_name["folder1/0.png"], cam_by_name["folder1/2.png"]);
  EXPECT_NE(cam_by_name["folder1/0.png"], cam_by_name["folder1/1.png"]);
  EXPECT_EQ(cam_by_name["folder2/0.png"], cam_by_name["folder2/1.png"]);
  EXPECT_NE(cam_by_name["folder1/0.png"], cam_by_name["folder2/0.png"]);
}

TEST(ImageReaderTest, SingleCameraPerResolutionResumeMixedExif) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.camera_mode = CameraMode::PER_RESOLUTION;
  CreateDirIfNotExists(options.image_path);

  Bitmap no_exif(16, 12, /*as_rgb=*/true);
  Bitmap with_exif(16, 12, /*as_rgb=*/true);
  with_exif.SetMetaData("Make", "Canon");
  with_exif.SetMetaData("Model", "EOS 5D");
  const int focal_35 = 35;
  with_exif.SetMetaData("Exif:FocalLengthIn35mmFilm", "int", &focal_35);

  ASSERT_TRUE(no_exif.Write(options.image_path / "0_no_exif.png"));
  ASSERT_TRUE(with_exif.Write(options.image_path / "1_exif.jpg"));

  // Pass 1: extract both and write keypoints/descriptors.
  FlatHashMap<std::string, camera_t> pass1_cams;
  {
    ImageReader reader(options, database.get());
    Rig rig;
    Camera camera;
    Image image;
    PosePrior pose_prior;
    Bitmap bitmap;
    Bitmap mask;
    for (int i = 0; i < 2; ++i) {
      ASSERT_EQ(
          ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
          ImageReader::Status::SUCCESS);
      pass1_cams[image.Name()] = camera.camera_id;
      const image_t image_id = database->WriteImage(image);
      database->WriteKeypoints(image_id, FeatureKeypoints(1));
      database->WriteDescriptors(
          image_id,
          FeatureDescriptors(FeatureExtractorType::SIFT,
                             FeatureDescriptorsData::Zero(1, 128)));
    }
  }
  ASSERT_EQ(database->NumCameras(), 2);
  ASSERT_NE(pass1_cams["0_no_exif.png"], pass1_cams["1_exif.jpg"]);

  // Pass 2: add another EXIF-less and EXIF image at the same resolution.
  ASSERT_TRUE(no_exif.Write(options.image_path / "2_no_exif.png"));
  ASSERT_TRUE(with_exif.Write(options.image_path / "3_exif.jpg"));
  {
    ImageReader reader(options, database.get());
    Rig rig;
    Camera camera;
    Image image;
    PosePrior pose_prior;
    Bitmap bitmap;
    Bitmap mask;
    ASSERT_EQ(
        ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::IMAGE_EXISTS);
    ASSERT_EQ(
        ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::IMAGE_EXISTS);
    ASSERT_EQ(
        ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    EXPECT_EQ(image.Name(), "2_no_exif.png");
    EXPECT_EQ(camera.camera_id, pass1_cams["0_no_exif.png"]);
    ASSERT_EQ(
        ReadNext(reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    EXPECT_EQ(image.Name(), "3_exif.jpg");
    EXPECT_EQ(camera.camera_id, pass1_cams["1_exif.jpg"]);
  }
  EXPECT_EQ(database->NumCameras(), 2);
}

TEST(ImageReaderTest, ExistingCameraIdCheckModeCombinations) {
  ImageReaderOptions options;
  options.existing_camera_id = 1;

  options.camera_mode = CameraMode::AUTO;
  EXPECT_TRUE(options.Check());

  options.camera_mode = CameraMode::SINGLE;
  EXPECT_TRUE(options.Check());

  options.camera_mode = CameraMode::PER_FOLDER;
  EXPECT_FALSE(options.Check());

  options.camera_mode = CameraMode::PER_IMAGE;
  EXPECT_FALSE(options.Check());

  options.camera_mode = CameraMode::PER_RESOLUTION;
  EXPECT_FALSE(options.Check());

  options.camera_mode = CameraMode::PER_FOLDER_AND_RESOLUTION;
  EXPECT_FALSE(options.Check());
}

TEST(ImageReaderTest, AutoModeExifGrouping) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();

  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  CreateDirIfNotExists(options.image_path);

  // Partial EXIF (Make+Model without focal, or focal without Make/Model) must
  // stay per-image in AUTO mode.
  Bitmap make_model_only(20, 16, /*as_rgb=*/true);
  make_model_only.SetMetaData("Make", "Canon");
  make_model_only.SetMetaData("Model", "EOS 5D");
  ASSERT_TRUE(make_model_only.Write(options.image_path / "0_mm_a.jpg"));
  ASSERT_TRUE(make_model_only.Write(options.image_path / "1_mm_b.jpg"));

  Bitmap focal_only(20, 16, /*as_rgb=*/true);
  const float focal_50 = 50.f;
  focal_only.SetMetaData("Exif:FocalLength", "float", &focal_50);
  ASSERT_TRUE(focal_only.Write(options.image_path / "2_f_a.jpg"));
  ASSERT_TRUE(focal_only.Write(options.image_path / "3_f_b.jpg"));

  // Full EXIF with physical Exif:FocalLength only groups together.
  Bitmap phys_focal(20, 16, /*as_rgb=*/true);
  phys_focal.SetMetaData("Make", "Canon");
  phys_focal.SetMetaData("Model", "EOS 5D");
  const float focal_24 = 24.f;
  phys_focal.SetMetaData("Exif:FocalLength", "float", &focal_24);
  ASSERT_TRUE(phys_focal.Write(options.image_path / "4_phys_a.jpg"));
  ASSERT_TRUE(phys_focal.Write(options.image_path / "5_phys_b.jpg"));

  // Full EXIF with identical FocalLengthIn35mmFilm groups together even if
  // physical Exif:FocalLength differs/is absent (matches ExifCameraModel()).
  Bitmap f35_a(20, 16, /*as_rgb=*/true);
  f35_a.SetMetaData("Make", "Canon");
  f35_a.SetMetaData("Model", "EOS 5D");
  const int focal_35 = 35;
  f35_a.SetMetaData("Exif:FocalLengthIn35mmFilm", "int", &focal_35);
  ASSERT_TRUE(f35_a.Write(options.image_path / "6_f35_a.jpg"));

  Bitmap f35_b(20, 16, /*as_rgb=*/true);
  f35_b.SetMetaData("Make", "Canon");
  f35_b.SetMetaData("Model", "EOS 5D");
  f35_b.SetMetaData("Exif:FocalLengthIn35mmFilm", "int", &focal_35);
  const float focal_22 = 22.f;
  f35_b.SetMetaData("Exif:FocalLength", "float", &focal_22);
  ASSERT_TRUE(f35_b.Write(options.image_path / "7_f35_b.jpg"));

  ImageReader image_reader(options, database.get());
  ASSERT_EQ(image_reader.NumImages(), 8);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;
  FlatHashMap<std::string, camera_t> cam_by_name;
  for (int i = 0; i < 8; ++i) {
    ASSERT_EQ(
        ReadNext(
            image_reader, &rig, &camera, &image, &pose_prior, &bitmap, &mask),
        ImageReader::Status::SUCCESS);
    cam_by_name[image.Name()] = camera.camera_id;
  }

  // 4 partial-EXIF images (4 cams) + 1 phys-focal cam + 1 f35 cam = 6 cameras.
  EXPECT_EQ(database->NumCameras(), 6);
  EXPECT_NE(cam_by_name["0_mm_a.jpg"], cam_by_name["1_mm_b.jpg"]);
  EXPECT_NE(cam_by_name["2_f_a.jpg"], cam_by_name["3_f_b.jpg"]);
  EXPECT_EQ(cam_by_name["4_phys_a.jpg"], cam_by_name["5_phys_b.jpg"]);
  EXPECT_EQ(cam_by_name["6_f35_a.jpg"], cam_by_name["7_f35_b.jpg"]);
  EXPECT_NE(cam_by_name["4_phys_a.jpg"], cam_by_name["6_f35_a.jpg"]);
}

TEST(ImageReaderTest, ReadOutOfOrderAndDownscale) {
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  const auto test_dir = CreateTestDir();
  ImageReaderOptions options;
  options.image_path = test_dir / "images";
  options.camera_mode = CameraMode::SINGLE;
  CreateDirIfNotExists(options.image_path);

  Bitmap src(200, 100, /*as_rgb=*/true);
  src.Fill(BitmapColor<uint8_t>(40, 80, 120));
  ASSERT_TRUE(src.Write(options.image_path / "0.png"));
  ASSERT_TRUE(src.Write(options.image_path / "1.png"));

  ImageReader reader(options, database.get());
  ASSERT_EQ(reader.NumImages(), 2);

  // Read image 1 first (out of order), then image 0 with max_image_size = 100.
  auto raw1 = reader.Read(/*image_index=*/1, /*max_image_size=*/100);
  auto raw0 = reader.Read(/*image_index=*/0, /*max_image_size=*/100);

  Rig rig;
  Camera camera;
  Image image;
  PosePrior pose_prior;
  Bitmap bitmap;
  Bitmap mask;

  // Passing raw1 while NextIndex() == 0 must throw without advancing index.
  EXPECT_THROW(
      reader.Next(
          std::move(raw1), &rig, &camera, &image, &pose_prior, &bitmap, &mask),
      std::invalid_argument);
  EXPECT_EQ(reader.NextIndex(), 0);

  // Consuming raw0 yields downscaled bitmap (100x50) with full-res camera
  // dimensions (200x100).
  ASSERT_EQ(
      reader.Next(
          std::move(raw0), &rig, &camera, &image, &pose_prior, &bitmap, &mask),
      ImageReader::Status::SUCCESS);
  EXPECT_EQ(camera.width, 200);
  EXPECT_EQ(camera.height, 100);
  EXPECT_EQ(bitmap.Width(), 100);
  EXPECT_EQ(bitmap.Height(), 50);
  EXPECT_EQ(reader.NextIndex(), 1);

  // Verify skip_pixels fallback: if features exist during Read() but are
  // removed before Next(), Next() falls back to reading full pixels.
  image.SetName("1.png");
  image.SetCameraId(camera.camera_id);
  const image_t img1_id = database->WriteImage(image);
  database->WriteKeypoints(img1_id, FeatureKeypoints(1));
  database->WriteDescriptors(
      img1_id,
      FeatureDescriptors(FeatureExtractorType::SIFT,
                         FeatureDescriptorsData::Zero(1, 128)));

  auto raw1_skip = reader.Read(/*image_index=*/1, /*max_image_size=*/100);
  EXPECT_TRUE(raw1_skip.skip_pixels);
  EXPECT_EQ(raw1_skip.bitmap, nullptr);

  database->ClearKeypoints();
  ASSERT_EQ(reader.Next(std::move(raw1_skip),
                        &rig,
                        &camera,
                        &image,
                        &pose_prior,
                        &bitmap,
                        &mask),
            ImageReader::Status::SUCCESS);
  EXPECT_EQ(camera.width, 200);
  EXPECT_EQ(camera.height, 100);
  EXPECT_EQ(bitmap.Width(), 100);
  EXPECT_EQ(bitmap.Height(), 50);
  EXPECT_EQ(reader.NextIndex(), 2);
}

}  // namespace
}  // namespace colmap
