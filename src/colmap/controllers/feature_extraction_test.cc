// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/feature_extraction.h"

#include "colmap/scene/database.h"
#include "colmap/util/file.h"
#include "colmap/util/testing.h"

#include <chrono>
#include <fstream>
#include <future>
#include <stdexcept>
#include <thread>

#include <gtest/gtest.h>
#include <sqlite3.h>

namespace colmap {
namespace {

Bitmap CreateTestBitmap() {
  Bitmap bitmap(100, 100, /*as_rgb=*/false);
  bitmap.Fill(BitmapColor<uint8_t>(0));
  for (int y = 30; y < 70; ++y) {
    for (int x = 30; x < 70; ++x) {
      bitmap.SetPixel(x, y, BitmapColor<uint8_t>(255));
    }
  }
  return bitmap;
}

void WriteTexturedBitmap(const std::filesystem::path& path, int w, int h) {
  Bitmap bmp(w, h, /*as_rgb=*/true);
  bmp.Fill(BitmapColor<uint8_t>(20, 30, 40));
  for (int y = h / 4; y < (3 * h) / 4; ++y) {
    for (int x = w / 4; x < (3 * w) / 4; ++x) {
      const uint8_t v = ((x / 8 + y / 8) % 2 == 0) ? 230 : 40;
      bmp.SetPixel(x, y, BitmapColor<uint8_t>(v, v, v));
    }
  }
  ASSERT_TRUE(bmp.Write(path));
}

TEST(CreateFeatureExtractorController, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(image_path);

  // Create test images
  const int kNumImages = 2;
  const Bitmap test_bitmap = CreateTestBitmap();
  for (int i = 0; i < kNumImages; ++i) {
    test_bitmap.Write(image_path / (std::to_string(i) + ".png"));
  }

  // Set up options
  ImageReaderOptions reader_options;
  reader_options.image_path = image_path;

  FeatureExtractionOptions extraction_options;
  extraction_options.use_gpu = false;
  extraction_options.num_threads = kNumImages;

  // Create and run the controller
  auto controller = CreateFeatureExtractorController(
      database_path, reader_options, extraction_options);
  ASSERT_NE(controller, nullptr);
  controller->Start();
  controller->Wait();

  // Verify results in database
  auto database = Database::Open(database_path);
  const std::vector<Image> images = database->ReadAllImages();
  EXPECT_EQ(images.size(), kNumImages);

  for (const auto& image : images) {
    EXPECT_TRUE(database->ExistsKeypoints(image.ImageId()));
    EXPECT_TRUE(database->ExistsDescriptors(image.ImageId()));

    const FeatureKeypoints keypoints = database->ReadKeypoints(image.ImageId());
    const FeatureDescriptors descriptors =
        database->ReadDescriptors(image.ImageId());

    // Check that features were extracted
    EXPECT_GT(keypoints.size(), 0);
    EXPECT_EQ(keypoints.size(), descriptors.data.rows());
    EXPECT_EQ(descriptors.type, FeatureExtractorType::SIFT);
    EXPECT_EQ(descriptors.data.cols(), 128);
  }
}

TEST(CreateFeatureExtractorController, WithCameraMask) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  const auto image_path = test_dir / "images";
  const auto mask_path = test_dir / "mask.png";
  CreateDirIfNotExists(image_path);

  // Create test image with features
  const Bitmap test_bitmap = CreateTestBitmap();
  test_bitmap.Write(image_path / "test.png");

  // Create a mask that only allows the center region (white = keep, black =
  // mask) The test bitmap has a white square from (30,30) to (70,70) We'll
  // create a mask that only keeps a smaller region
  Bitmap mask_bitmap(100, 100, /*as_rgb=*/false);
  mask_bitmap.Fill(BitmapColor<uint8_t>(0));  // Start with all black (masked)

  // Only keep center region (40,40) to (60,60)
  for (int y = 40; y < 60; ++y) {
    for (int x = 40; x < 60; ++x) {
      mask_bitmap.SetPixel(x, y, BitmapColor<uint8_t>(255));  // White = keep
    }
  }
  mask_bitmap.Write(mask_path);

  // Extract features without mask first to get baseline
  ImageReaderOptions reader_options_no_mask;
  reader_options_no_mask.image_path = image_path;

  FeatureExtractionOptions extraction_options;
  extraction_options.use_gpu = false;
  extraction_options.num_threads = 1;

  auto controller = CreateFeatureExtractorController(
      database_path, reader_options_no_mask, extraction_options);
  ASSERT_NE(controller, nullptr);
  controller->Start();
  controller->Wait();

  auto database = Database::Open(database_path);
  std::vector<Image> images = database->ReadAllImages();
  ASSERT_EQ(images.size(), 1);

  const size_t num_features_no_mask =
      database->ReadKeypoints(images[0].ImageId()).size();
  EXPECT_GT(num_features_no_mask, 0);

  // Now extract with mask
  const auto database_path_masked = test_dir / "database_masked.db";
  ImageReaderOptions reader_options_masked;
  reader_options_masked.image_path = image_path;
  reader_options_masked.camera_mask_path = mask_path;

  controller = CreateFeatureExtractorController(
      database_path_masked, reader_options_masked, extraction_options);
  ASSERT_NE(controller, nullptr);
  controller->Start();
  controller->Wait();

  auto database_masked = Database::Open(database_path_masked);
  images = database_masked->ReadAllImages();
  ASSERT_EQ(images.size(), 1);

  const FeatureKeypoints keypoints_masked =
      database_masked->ReadKeypoints(images[0].ImageId());
  const FeatureDescriptors descriptors_masked =
      database_masked->ReadDescriptors(images[0].ImageId());
  const size_t num_features_masked = keypoints_masked.size();

  // With mask, should have fewer features
  EXPECT_LT(num_features_masked, num_features_no_mask);
  EXPECT_GT(num_features_masked, 0);  // But should still have some features

  // All remaining keypoints should be within the unmasked region (40-60, 40-60)
  for (const auto& kp : keypoints_masked) {
    EXPECT_GE(kp.x, 40.0f);
    EXPECT_LT(kp.x, 60.0f);
    EXPECT_GE(kp.y, 40.0f);
    EXPECT_LT(kp.y, 60.0f);
  }

  // Descriptors should match keypoints count
  EXPECT_EQ(descriptors_masked.data.rows(), keypoints_masked.size());
  EXPECT_EQ(descriptors_masked.type, FeatureExtractorType::SIFT);
  EXPECT_EQ(descriptors_masked.data.cols(), 128);
}

TEST(CreateFeatureImporterController, Nominal) {
  const auto test_dir = CreateTestDir();
  const auto database_path = test_dir / "database.db";
  const auto image_path = test_dir / "images";
  const auto import_path = test_dir / "features";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(import_path);

  const int kNumImages = 2;
  const int kNumFeatures = 3;

  // Create test images
  const Bitmap test_bitmap = CreateTestBitmap();
  for (int i = 0; i < kNumImages; ++i) {
    test_bitmap.Write(image_path / (std::to_string(i) + ".png"));
  }

  // Create feature text files for each image
  for (int i = 0; i < kNumImages; ++i) {
    const auto feature_file = import_path / (std::to_string(i) + ".png.txt");
    std::ofstream file(feature_file);
    ASSERT_TRUE(file.is_open());

    // Write header: num_features dimension
    const int kDimension = 128;
    file << kNumFeatures << " " << kDimension << "\n";

    // Write features: x y scale orientation descriptor[0..127]
    for (int j = 0; j < kNumFeatures; ++j) {
      // Keypoint data
      file << (10.0f + j * 5.0f) << " "  // x
           << (20.0f + j * 5.0f) << " "  // y
           << (1.5f + j * 0.1f) << " "   // scale
           << (0.5f + j * 0.2f);         // orientation

      // Descriptor data (128 values)
      for (int k = 0; k < kDimension; ++k) {
        file << " " << ((j * kDimension + k) % 256);
      }
      file << "\n";
    }
  }

  // Set up options
  ImageReaderOptions reader_options;
  reader_options.image_path = image_path;

  // Create and run the controller
  auto controller = CreateFeatureImporterController(
      database_path, reader_options, import_path);
  ASSERT_NE(controller, nullptr);
  controller->Start();
  controller->Wait();

  // Verify results in database
  auto database = Database::Open(database_path);
  const std::vector<Image> images = database->ReadAllImages();
  EXPECT_EQ(images.size(), kNumImages);

  for (const auto& image : images) {
    EXPECT_TRUE(database->ExistsKeypoints(image.ImageId()));
    EXPECT_TRUE(database->ExistsDescriptors(image.ImageId()));

    const FeatureKeypoints keypoints = database->ReadKeypoints(image.ImageId());
    const FeatureDescriptors descriptors =
        database->ReadDescriptors(image.ImageId());

    // Check that features were imported correctly
    EXPECT_EQ(keypoints.size(), kNumFeatures);
    EXPECT_EQ(descriptors.type, FeatureExtractorType::SIFT);
    EXPECT_EQ(descriptors.data.rows(), kNumFeatures);
    EXPECT_EQ(descriptors.data.cols(), 128);

    // Verify some keypoint values
    EXPECT_FLOAT_EQ(keypoints[0].x, 10.0f);
    EXPECT_FLOAT_EQ(keypoints[0].y, 20.0f);
  }
}

TEST(CreateFeatureExtractorController, MultiThreadedDeterministicAndResume) {
  const auto test_dir = CreateTestDir();
  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(image_path / "cam_a");
  CreateDirIfNotExists(image_path / "cam_b");

  // Create images in two folders with different resolutions (larger than
  // max_image_size = 80 so worker threads also exercise Thumbnail() resizing).
  for (int i = 0; i < 6; ++i) {
    WriteTexturedBitmap(
        image_path / "cam_a" / ("a_" + std::to_string(i) + ".png"), 160, 120);
    WriteTexturedBitmap(
        image_path / "cam_b" / ("b_" + std::to_string(i) + ".png"), 120, 160);
  }
  // Include a corrupt file to verify error handling does not disrupt ordering.
  {
    std::ofstream bad(image_path / "cam_a" / "a_corrupt.png", std::ios::binary);
    bad << "not a valid png";
  }

  auto run_extraction = [&](const std::filesystem::path& db_path,
                            int num_threads,
                            CameraMode camera_mode = CameraMode::PER_FOLDER,
                            const std::vector<std::string>& names = {}) {
    ImageReaderOptions reader_options;
    reader_options.image_path = image_path;
    reader_options.camera_mode = camera_mode;
    reader_options.image_names = names;

    FeatureExtractionOptions extraction_options;
    extraction_options.use_gpu = false;
    extraction_options.num_threads = num_threads;
    extraction_options.max_image_size = 80;

    auto controller = CreateFeatureExtractorController(
        db_path, reader_options, extraction_options);
    ASSERT_NE(controller, nullptr);
    controller->Start();
    controller->Wait();
  };

  const auto db_single_path = test_dir / "single.db";
  const auto db_multi_path = test_dir / "multi.db";
  run_extraction(db_single_path, /*num_threads=*/1);
  run_extraction(db_multi_path, /*num_threads=*/4);

  auto db_single = Database::Open(db_single_path);
  auto db_multi = Database::Open(db_multi_path);
  ASSERT_EQ(db_multi->NumCameras(), 2);
  ASSERT_EQ(db_multi->NumImages(), 12);
  EXPECT_EQ(db_multi->NumCameras(), db_single->NumCameras());
  EXPECT_EQ(db_multi->NumImages(), db_single->NumImages());

  // Verify exact full-resolution camera dimensions (not 80x60 thumbnails),
  // deterministic camera grouping, and rescaled keypoint coordinates.
  const Camera cam1 = db_multi->ReadCamera(1);
  const Camera cam2 = db_multi->ReadCamera(2);
  EXPECT_EQ(cam1.width, 160);
  EXPECT_EQ(cam1.height, 120);
  EXPECT_EQ(cam2.width, 120);
  EXPECT_EQ(cam2.height, 160);

  for (const Camera& cam_ref : db_single->ReadAllCameras()) {
    const Camera cam_mt = db_multi->ReadCamera(cam_ref.camera_id);
    EXPECT_EQ(cam_mt.width, cam_ref.width);
    EXPECT_EQ(cam_mt.height, cam_ref.height);
    EXPECT_EQ(cam_mt.params, cam_ref.params);
  }
  bool saw_rescaled_coord = false;
  for (const Image& img_ref : db_single->ReadAllImages()) {
    const auto img_mt_opt = db_multi->ReadImageWithName(img_ref.Name());
    ASSERT_TRUE(img_mt_opt.has_value());
    EXPECT_EQ(img_mt_opt->CameraId(), img_ref.CameraId());
    const auto kps_ref = db_single->ReadKeypoints(img_ref.ImageId());
    const auto kps_mt = db_multi->ReadKeypoints(img_mt_opt->ImageId());
    EXPECT_EQ(kps_mt.size(), kps_ref.size());
    EXPECT_GT(kps_mt.size(), 0);
    for (const auto& kp : kps_mt) {
      if (kp.x > 80.0f || kp.y > 80.0f) {
        saw_rescaled_coord = true;
      }
    }
  }
  EXPECT_TRUE(saw_rescaled_coord);

  // Resume test in PER_RESOLUTION mode (exercises skip_pixels header-only
  // path): extract a subset, tag one image's keypoints with a sentinel, then
  // run over all images (plus a duplicate image name) with 4 threads.
  const auto db_resume_path = test_dir / "resume.db";
  run_extraction(db_resume_path,
                 /*num_threads=*/2,
                 CameraMode::PER_RESOLUTION,
                 {"cam_a/a_0.png", "cam_a/a_0.png", "cam_b/b_0.png"});
  {
    auto db_resume = Database::Open(db_resume_path);
    ASSERT_EQ(db_resume->NumImages(), 2);
    ASSERT_EQ(db_resume->NumCameras(), 2);
    const Image img0 = db_resume->ReadImageWithName("cam_a/a_0.png").value();
    db_resume->UpdateKeypoints(img0.ImageId(),
                               FeatureKeypoints{FeatureKeypoint(12.5f, 34.5f)});
  }
  run_extraction(db_resume_path, /*num_threads=*/4, CameraMode::PER_RESOLUTION);
  {
    auto db_resume = Database::Open(db_resume_path);
    EXPECT_EQ(db_resume->NumImages(), 12);
    EXPECT_EQ(db_resume->NumCameras(), 2);
    const Image img0 = db_resume->ReadImageWithName("cam_a/a_0.png").value();
    const auto kps0 = db_resume->ReadKeypoints(img0.ImageId());
    ASSERT_EQ(kps0.size(), 1);
    EXPECT_FLOAT_EQ(kps0[0].x, 12.5f);
    EXPECT_FLOAT_EQ(kps0[0].y, 34.5f);
  }
}

TEST(CreateFeatureExtractorController,
     MultiThreadedWithPerImageMasksAndDownscale) {
  const auto test_dir = CreateTestDir();
  const auto image_path = test_dir / "images";
  const auto mask_path = test_dir / "masks";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(mask_path);

  Bitmap left_mask(160, 120, /*as_rgb=*/false);
  left_mask.Fill(BitmapColor<uint8_t>(0));
  Bitmap right_mask(160, 120, /*as_rgb=*/false);
  right_mask.Fill(BitmapColor<uint8_t>(0));
  for (int y = 0; y < 120; ++y) {
    for (int x = 0; x < 80; ++x) {
      left_mask.SetPixel(x, y, BitmapColor<uint8_t>(255));
    }
    for (int x = 80; x < 160; ++x) {
      right_mask.SetPixel(x, y, BitmapColor<uint8_t>(255));
    }
  }

  // Create 10 masked images (> has_per_image_masks queue_size=4 and
  // max_in_flight=8) plus one image with a missing mask.
  constexpr int kNumValidImages = 10;
  for (int i = 0; i < kNumValidImages; ++i) {
    const std::string name = "img_" + std::to_string(i) + ".png";
    WriteTexturedBitmap(image_path / name, 160, 120);
    const Bitmap& mask = (i % 2 == 0) ? left_mask : right_mask;
    ASSERT_TRUE(mask.Write(mask_path / (name + ".png")));
  }
  WriteTexturedBitmap(image_path / "missing_mask.png", 160, 120);

  ImageReaderOptions reader_options;
  reader_options.image_path = image_path;
  reader_options.mask_path = mask_path;
  reader_options.camera_mode = CameraMode::SINGLE;

  FeatureExtractionOptions extraction_options;
  extraction_options.use_gpu = false;
  extraction_options.num_threads = 4;
  extraction_options.max_image_size = 80;

  const auto db_path = test_dir / "masked.db";
  auto controller = CreateFeatureExtractorController(
      db_path, reader_options, extraction_options);
  ASSERT_NE(controller, nullptr);
  controller->Start();
  controller->Wait();

  auto db = Database::Open(db_path);
  ASSERT_EQ(db->NumCameras(), 1);
  ASSERT_EQ(db->NumImages(), kNumValidImages);
  const Camera cam = db->ReadCamera(1);
  EXPECT_EQ(cam.width, 160);
  EXPECT_EQ(cam.height, 120);

  for (int i = 0; i < kNumValidImages; ++i) {
    const std::string name = "img_" + std::to_string(i) + ".png";
    const auto img = db->ReadImageWithName(name);
    ASSERT_TRUE(img.has_value());
    const auto kps = db->ReadKeypoints(img->ImageId());
    const auto descs = db->ReadDescriptors(img->ImageId());
    EXPECT_GT(kps.size(), 0);
    EXPECT_EQ(descs.data.rows(), kps.size());
    for (const auto& kp : kps) {
      if (i % 2 == 0) {
        EXPECT_LT(kp.x, 80.0f);
      } else {
        EXPECT_GE(kp.x, 80.0f);
      }
    }
  }
}

TEST(CreateFeatureExtractorController, EarlyStop) {
  const auto test_dir = CreateTestDir();
  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(image_path);

  constexpr int kNumImages = 24;
  for (int i = 0; i < kNumImages; ++i) {
    WriteTexturedBitmap(
        image_path / ("img_" + std::to_string(i) + ".png"), 160, 120);
  }

  for (const bool stop_immediately : {true, false}) {
    SCOPED_TRACE(stop_immediately);
    const auto db_path =
        test_dir / (stop_immediately ? "stop_immediate.db" : "stop_mid.db");

    ImageReaderOptions reader_options;
    reader_options.image_path = image_path;
    reader_options.camera_mode = CameraMode::SINGLE;

    FeatureExtractionOptions extraction_options;
    extraction_options.use_gpu = false;
    extraction_options.num_threads = 4;
    extraction_options.max_image_size = 160;

    auto controller = CreateFeatureExtractorController(
        db_path, reader_options, extraction_options);
    ASSERT_NE(controller, nullptr);

    std::promise<void> started;
    controller->AddCallback(Thread::STARTED_CALLBACK, [&]() {
      if (stop_immediately) {
        controller->Stop();
      }
      started.set_value();
    });

    controller->Start();
    started.get_future().wait();
    if (!stop_immediately) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      controller->Stop();
    }
    EXPECT_NO_THROW(controller->Wait());

    auto db = Database::Open(db_path);
    const auto images = db->ReadAllImages();
    if (stop_immediately) {
      EXPECT_EQ(images.size(), 0);
    } else {
      EXPECT_LE(images.size(), kNumImages);
    }
    for (const auto& img : images) {
      EXPECT_TRUE(db->ExistsKeypoints(img.ImageId()));
      EXPECT_TRUE(db->ExistsDescriptors(img.ImageId()));
    }
  }
}

TEST(CreateFeatureExtractorController, WriterExceptionShutsDownCleanly) {
  const auto test_dir = CreateTestDir();
  const auto image_path = test_dir / "images";
  CreateDirIfNotExists(image_path);

  // Test both <= queue_size (draining shutdown path) and > queue_size
  // (backpressure Push() path) with num_threads = 2 (queue_size = 2).
  for (const int num_images : {2, 16}) {
    SCOPED_TRACE(num_images);
    const auto subdir = image_path / ("n_" + std::to_string(num_images));
    CreateDirIfNotExists(subdir);
    for (int i = 0; i < num_images; ++i) {
      WriteTexturedBitmap(
          subdir / ("img_" + std::to_string(i) + ".png"), 160, 120);
    }

    const auto db_path =
        test_dir / ("fail_writer_" + std::to_string(num_images) + ".db");
    // Initialize the schema, then install a trigger that fails writer inserts.
    {
      auto db = Database::Open(db_path);
      db->ClearAllTables();
    }
    sqlite3* raw_db = nullptr;
    ASSERT_EQ(sqlite3_open(db_path.string().c_str(), &raw_db), SQLITE_OK);
    char* err_msg = nullptr;
    const int rc = sqlite3_exec(
        raw_db,
        "CREATE TRIGGER IF NOT EXISTS fail_keypoints_insert "
        "BEFORE INSERT ON keypoints "
        "BEGIN SELECT RAISE(ABORT, 'simulated writer failure'); END;",
        nullptr,
        nullptr,
        &err_msg);
    if (err_msg != nullptr) {
      sqlite3_free(err_msg);
    }
    ASSERT_EQ(rc, SQLITE_OK);
    ASSERT_EQ(sqlite3_close(raw_db), SQLITE_OK);

    ImageReaderOptions reader_options;
    reader_options.image_path = subdir;
    reader_options.camera_mode = CameraMode::SINGLE;

    FeatureExtractionOptions extraction_options;
    extraction_options.use_gpu = false;
    extraction_options.num_threads = 2;
    extraction_options.max_image_size = 80;

    auto controller = CreateFeatureExtractorController(
        db_path, reader_options, extraction_options);
    ASSERT_NE(controller, nullptr);
    controller->Start();
    EXPECT_THROW(controller->Wait(), std::runtime_error);
  }
}

}  // namespace
}  // namespace colmap
