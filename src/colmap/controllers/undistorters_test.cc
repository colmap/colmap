// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/controllers/undistorters.h"

#include "colmap/scene/synthetic.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/util/file.h"
#include "colmap/util/string.h"
#include "colmap/util/testing.h"

#include <filesystem>
#include <fstream>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

Reconstruction CreateSyntheticReconstructionWithBitmaps(
    const std::filesystem::path& image_path,
    int num_images = 2,
    int image_width = 100,
    int image_height = 100,
    const std::string& image_extension = ".png",
    CameraModelId camera_model_id = SimpleRadialCameraModel::model_id,
    const std::vector<double>& camera_params = {1280, 512, 384, 0.05}) {
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = num_images;
  synthetic_dataset_options.camera_width = image_width;
  synthetic_dataset_options.camera_height = image_height;
  synthetic_dataset_options.camera_model_id = camera_model_id;
  synthetic_dataset_options.camera_params = camera_params;
  synthetic_dataset_options.image_extension = image_extension;

  Reconstruction reconstruction;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Create dummy images.
  for (const auto& [image_id, image] : reconstruction.Images()) {
    Bitmap bitmap(image_width, image_height, true);
    bitmap.Fill(BitmapColor<uint8_t>(128, 128, 128));
    bitmap.Write(image_path / image.Name());
  }

  return reconstruction;
}

// Every generated COLMAP command must end at its --output_path line.
void ExpectCommandsTerminated(const std::filesystem::path& script) {
  int num_output_paths = 0;
  for (const auto& line : ReadTextFileLines(script)) {
    if (StringContains(line, "--output_path")) {
      ++num_output_paths;
      EXPECT_NE(line.back(), '\\') << line;
    }
  }
  EXPECT_EQ(num_output_paths, 3);
}

TEST(COLMAPUndistorter, Integration) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  // Create synthetic reconstruction with dummy images.
  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path);

  // Run COLMAP undistorter.
  COLMAPUndistorter undistorter(COLMAPUndistorter::Options(),
                                UndistortCameraOptions(),
                                reconstruction,
                                image_path,
                                output_path);
  undistorter.Run();

  // Verify output directories were created.
  EXPECT_TRUE(ExistsDir(output_path / "images"));
  EXPECT_TRUE(ExistsDir(output_path / "sparse"));
  EXPECT_TRUE(ExistsDir(output_path / "stereo"));

  // Verify undistorted images were written.
  for (const auto& [image_id, image] : reconstruction.Images()) {
    EXPECT_TRUE(ExistsFile(output_path / "images" / image.Name()));
  }

  // Expect dense reconstruction files to be written.
  EXPECT_TRUE(ExistsFile(output_path / "stereo/patch-match.cfg"));
  EXPECT_TRUE(ExistsFile(output_path / "stereo/fusion.cfg"));
  ExpectCommandsTerminated(output_path / "run-colmap-geometric.sh");

  for (const char* mode : {"geometric", "photometric"}) {
    const auto lines =
        ReadTextFileLines(output_path / StringPrintf("run-colmap-%s.sh", mode));
    for (const char* command : {"patch_match_stereo",
                                "stereo_fusion",
                                "poisson_mesher",
                                "delaunay_mesher"}) {
      EXPECT_THAT(lines,
                  testing::Contains(testing::StartsWith(StringPrintf(
                      "\"$COLMAP_EXE_PATH/colmap\" %s ", command))));
    }
  }
}

TEST(COLMAPUndistorter, UndistortsZeroDistortionFisheyeCameras) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  // SIMPLE_FISHEYE has no distortion parameters, but MVS needs pinhole cameras.
  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(
          image_path,
          /*num_images=*/1,
          /*image_width=*/100,
          /*image_height=*/100,
          /*image_extension=*/".png",
          SimpleFisheyeCameraModel::model_id,
          /*camera_params=*/{50, 50, 50});

  COLMAPUndistorter undistorter(COLMAPUndistorter::Options(),
                                UndistortCameraOptions(),
                                reconstruction,
                                image_path,
                                output_path);
  undistorter.Run();

  Reconstruction undistorted_reconstruction;
  undistorted_reconstruction.Read(output_path / "sparse");
  EXPECT_EQ(undistorted_reconstruction.Camera(1).model_id,
            PinholeCameraModel::model_id);
}

TEST(COLMAPUndistorter, RegionOfInterest) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);
  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path,
                                               1,
                                               100,
                                               80,
                                               ".png",
                                               CameraModelId::kPinhole,
                                               {100, 100, 50, 40});
  UndistortCameraOptions camera_options;
  camera_options.roi_min_x = camera_options.roi_min_y = 0.25;
  camera_options.roi_max_x = camera_options.roi_max_y = 0.75;
  COLMAPUndistorter undistorter(COLMAPUndistorter::Options(),
                                camera_options,
                                reconstruction,
                                image_path,
                                output_path);
  undistorter.Run();

  Reconstruction output_reconstruction;
  output_reconstruction.Read(output_path / "sparse");
  EXPECT_EQ(output_reconstruction.Camera(1).width, 50);
  EXPECT_EQ(output_reconstruction.Camera(1).height, 40);
  Bitmap bitmap;
  ASSERT_TRUE(bitmap.Read(output_path / "images" /
                          reconstruction.Images().begin()->second.Name()));
  EXPECT_EQ(bitmap.Width(), 50);
  EXPECT_EQ(bitmap.Height(), 40);
}

TEST(COLMAPUndistorter, StopsPendingWork) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path, /*num_images=*/10);
  COLMAPUndistorter undistorter(COLMAPUndistorter::Options(),
                                UndistortCameraOptions(),
                                reconstruction,
                                image_path,
                                output_path);
  bool stop_checked = false;
  undistorter.SetCheckIfStoppedFunc([&stop_checked]() {
    stop_checked = true;
    return true;
  });
  undistorter.Run();

  EXPECT_TRUE(stop_checked);
  EXPECT_FALSE(ExistsFile(output_path / "stereo/patch-match.cfg"));
  EXPECT_FALSE(ExistsFile(output_path / "stereo/fusion.cfg"));
}

TEST(COLMAPUndistorter, SpecificImages) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  // Create synthetic reconstruction with dummy images.
  Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path,
                                               /*num_images=*/2,
                                               /*image_width=*/100,
                                               /*image_height=*/100,
                                               /*image_extension=*/".jpg");

  const Image& image = reconstruction.Image(reconstruction.RegImageIds()[0]);

  // Run COLMAP undistorter.
  COLMAPUndistorter::Options options;
  options.image_ids = {image.ImageId()};
  COLMAPUndistorter undistorter(options,
                                UndistortCameraOptions(),
                                reconstruction,
                                image_path,
                                output_path);
  undistorter.Run();

  // Verify that only the specified image was written.
  EXPECT_THAT(
      GetRecursiveFileList(output_path / "images"),
      testing::UnorderedElementsAre(output_path / "images" / image.Name()));
}

TEST(COLMAPUndistorter, JpegQuality) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  // Create synthetic reconstruction with dummy images.
  Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path,
                                               /*num_images=*/1,
                                               /*image_width=*/100,
                                               /*image_height=*/100,
                                               /*image_extension=*/".jpg");

  // Run COLMAP undistorter.
  COLMAPUndistorter::Options options;
  options.jpeg_quality = 50;
  COLMAPUndistorter undistorter(options,
                                UndistortCameraOptions(),
                                reconstruction,
                                image_path,
                                output_path);
  undistorter.Run();

  // Verify undistorted images were written.
  for (const auto& [image_id, image] : reconstruction.Images()) {
    EXPECT_TRUE(ExistsFile(output_path / "images" / image.Name()));
  }
}

TEST(COLMAPUndistorter, TargetCamera) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  // Already-undistorted images are also undistorted to the target camera
  // instead of being copied.
  Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path);
  for (const auto& [camera_id, _] : reconstruction.Cameras()) {
    reconstruction.Camera(camera_id) = Camera::CreateFromModelId(
        camera_id, CameraModelId::kPinhole, 100, 100, 100);
  }

  UndistortCameraOptions camera_options;
  camera_options.target_camera =
      Camera::CreateFromModelId(2, CameraModelId::kPinhole, 50, 60, 40);
  COLMAPUndistorter undistorter(COLMAPUndistorter::Options(),
                                camera_options,
                                reconstruction,
                                image_path,
                                output_path);
  undistorter.Run();

  for (const auto& [image_id, image] : reconstruction.Images()) {
    Bitmap bitmap;
    ASSERT_TRUE(bitmap.Read(output_path / "images" / image.Name()));
    EXPECT_EQ(bitmap.Width(), 60);
    EXPECT_EQ(bitmap.Height(), 40);
  }
  Reconstruction undistorted_reconstruction;
  undistorted_reconstruction.Read(output_path / "sparse");
  EXPECT_EQ(undistorted_reconstruction.NumCameras(),
            reconstruction.NumCameras());
  for (const auto& [camera_id, camera] : undistorted_reconstruction.Cameras()) {
    EXPECT_TRUE(reconstruction.ExistsCamera(camera_id));
    EXPECT_EQ(camera.width, 60);
    EXPECT_EQ(camera.height, 40);
    EXPECT_EQ(camera.params, camera_options.target_camera->params);
  }
}

TEST(PMVSUndistorter, Integration) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "pmvs_output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  // Create synthetic reconstruction with dummy images. The camera must fit the
  // image so that both images observe common 3D points.
  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(
          image_path,
          /*num_images=*/2,
          /*image_width=*/100,
          /*image_height=*/100,
          ".png",
          SimpleRadialCameraModel::model_id,
          {100, 50, 50, 0.05});

  // Run PMVS undistorter.
  PMVSUndistorter undistorter(PMVSUndistorter::Options(),
                              UndistortCameraOptions(),
                              reconstruction,
                              image_path,
                              output_path);
  undistorter.Run();

  // Verify PMVS output structure was created (under pmvs/ subdirectory).
  EXPECT_TRUE(ExistsDir(output_path / "pmvs"));
  EXPECT_TRUE(ExistsDir(output_path / "pmvs" / "models"));
  EXPECT_TRUE(ExistsDir(output_path / "pmvs" / "txt"));
  EXPECT_TRUE(ExistsDir(output_path / "pmvs" / "visualize"));

  // Verify undistorted images were written with numbered names.
  // PMVS writes images as 00000000.jpg, 00000001.jpg, etc.
  const size_t num_images = reconstruction.NumRegImages();
  for (size_t i = 0; i < num_images; ++i) {
    const std::string image_name = StringPrintf("%08zu.jpg", i);
    EXPECT_TRUE(ExistsFile(output_path / "pmvs" / "visualize" / image_name));
  }
  ExpectCommandsTerminated(output_path / "run-cmvs-colmap-geometric.sh");

  EXPECT_THAT(ReadTextFileLines(output_path / "run-pmvs.sh"),
              testing::Contains("\"$PMVS_EXE_PATH/pmvs2\" pmvs/ option-all"));
  EXPECT_THAT(ReadTextFileLines(output_path / "run-cmvs-pmvs.sh"),
              testing::Contains("\"$PMVS_EXE_PATH/pmvs2\" pmvs/ $option_name"));
  for (const char* script : {"run-cmvs-pmvs.sh",
                             "run-cmvs-colmap-geometric.sh",
                             "run-cmvs-colmap-photometric.sh"}) {
    const auto lines = ReadTextFileLines(output_path / script);
    for (const char* tool : {"cmvs", "genOption"}) {
      EXPECT_THAT(
          lines,
          testing::Contains(StringPrintf("\"$PMVS_EXE_PATH/%s\" pmvs/", tool)));
    }
  }

  // Visibility refers to the exported image indices, not the image IDs.
  EXPECT_THAT(ReadTextFileLines(output_path / "pmvs" / "vis.dat"),
              testing::ElementsAre("VISDATA", "2", "0 1 1", "1 1 0"));
}

TEST(CMPMVSUndistorter, Integration) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "cmpmvs_output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  // Create synthetic reconstruction with dummy images.
  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path);

  // Run CMP-MVS undistorter.
  CMPMVSUndistorter undistorter(CMPMVSUndistorter::Options(),
                                UndistortCameraOptions(),
                                reconstruction,
                                image_path,
                                output_path);
  undistorter.Run();

  // Verify CMP-MVS output structure was created.
  EXPECT_TRUE(ExistsDir(output_path));

  // Verify undistorted images were written with sequential numbering.
  // CMP-MVS writes images as 00001.jpg, 00002.jpg, etc.
  const size_t num_images = reconstruction.NumRegImages();
  for (size_t i = 1; i <= num_images; ++i) {
    const std::string image_name = StringPrintf("%05zu.jpg", i);
    EXPECT_TRUE(ExistsFile(output_path / image_name));
  }
}

TEST(StandaloneImageUndistorter, Integration) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "pure_output";
  CreateDirIfNotExists(image_path);

  // Create synthetic reconstruction with dummy images.
  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path);

  StandaloneImageUndistorter::Options options;
  for (const auto& [_, image] : reconstruction.Images()) {
    options.image_names_and_cameras.emplace_back(image.Name(),
                                                 *image.CameraPtr());
  }

  // Run standalone image undistorter.
  StandaloneImageUndistorter undistorter(
      options, UndistortCameraOptions(), image_path, output_path);
  undistorter.Run();

  // Verify output directory was created.
  EXPECT_TRUE(ExistsDir(output_path));

  // Verify undistorted images were written.
  for (const auto& [image_name, camera] : options.image_names_and_cameras) {
    EXPECT_TRUE(ExistsFile(output_path / image_name));
  }
}

TEST(StandaloneImageUndistorter, NestedImagePaths) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const std::string image_name = "a/b/image.png";
  CreateDirIfNotExists((image_path / image_name).parent_path(),
                       /*recursive=*/true);
  ASSERT_TRUE(Bitmap(32, 24, true).Write(image_path / image_name));
  // PINHOLE images are copied, SIMPLE_RADIAL images are warped.
  for (const CameraModelId model_id :
       {CameraModelId::kPinhole, CameraModelId::kSimpleRadial}) {
    Camera camera = Camera::CreateFromModelId(1, model_id, 32, 32, 24);
    if (model_id == CameraModelId::kSimpleRadial) {
      camera.params[3] = 0.05;
    }
    const auto output_path = temp_dir / camera.ModelName();
    StandaloneImageUndistorter::Options options;
    options.image_names_and_cameras.emplace_back(image_name, camera);
    StandaloneImageUndistorter undistorter(
        options, UndistortCameraOptions(), image_path, output_path);
    undistorter.Run();
    EXPECT_TRUE(ExistsFile(output_path / image_name));
  }
}

TEST(StandaloneImageUndistorter, TargetCamera) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "pure_output";
  CreateDirIfNotExists(image_path);

  // Already-undistorted images are also undistorted to the target camera
  // instead of being copied.
  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path);
  StandaloneImageUndistorter::Options options;
  for (const auto& [_, image] : reconstruction.Images()) {
    options.image_names_and_cameras.emplace_back(
        image.Name(),
        Camera::CreateFromModelId(
            image.CameraId(), CameraModelId::kPinhole, 100, 100, 100));
  }
  // Spherical images are still copied, since the target camera only applies to
  // perspective cameras. Trailing bytes, which image readers ignore, are only
  // kept by copying.
  auto& [spherical_image_name, spherical_camera] =
      options.image_names_and_cameras.back();
  Bitmap spherical_bitmap;
  ASSERT_TRUE(spherical_bitmap.Read(image_path / spherical_image_name));
  {
    std::ofstream file(image_path / spherical_image_name,
                       std::ios::binary | std::ios::app);
    file << "trailing";
  }
  spherical_camera = Camera::CreateFromModelId(spherical_camera.camera_id,
                                               CameraModelId::kEquirectangular,
                                               /*focal_length=*/0.0,
                                               spherical_bitmap.Width(),
                                               spherical_bitmap.Height());

  UndistortCameraOptions camera_options;
  camera_options.target_camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 50, 60, 40);
  StandaloneImageUndistorter undistorter(
      options, camera_options, image_path, output_path);
  undistorter.Run();

  for (const auto& [image_name, camera] : options.image_names_and_cameras) {
    if (camera.IsSpherical()) {
      std::vector<char> output_data;
      ReadBinaryBlob(output_path / image_name, &output_data);
      std::vector<char> input_data;
      ReadBinaryBlob(image_path / image_name, &input_data);
      EXPECT_EQ(output_data, input_data);
      continue;
    }
    Bitmap bitmap;
    ASSERT_TRUE(bitmap.Read(output_path / image_name));
    EXPECT_EQ(bitmap.Width(), 60);
    EXPECT_EQ(bitmap.Height(), 40);
  }
}

TEST(StereoImageRectifier, Integration) {
  const auto temp_dir = CreateTestDir();
  const auto image_path = temp_dir / "input_images";
  const auto output_path = temp_dir / "stereo_output";
  CreateDirIfNotExists(image_path);
  CreateDirIfNotExists(output_path);

  // Create synthetic reconstruction with dummy images.
  const Reconstruction reconstruction =
      CreateSyntheticReconstructionWithBitmaps(image_path);

  // Create stereo pair from first two images.
  StereoImageRectifier::Options options;
  const std::vector<image_t> image_ids = reconstruction.RegImageIds();
  ASSERT_GE(image_ids.size(), 2);
  options.stereo_pairs.emplace_back(image_ids[0], image_ids[1]);

  // Run stereo image rectifier.
  StereoImageRectifier rectifier(options,
                                 UndistortCameraOptions(),
                                 reconstruction,
                                 image_path,
                                 output_path);
  rectifier.Run();

  // Verify output directory was created.
  EXPECT_TRUE(ExistsDir(output_path));

  // Verify rectified images were written.
  // StereoImageRectifier creates a subdirectory for each stereo pair.
  const auto& image1 = reconstruction.Image(options.stereo_pairs[0].first);
  const auto& image2 = reconstruction.Image(options.stereo_pairs[0].second);
  const std::string stereo_pair_name =
      StringPrintf("%s-%s", image1.Name().c_str(), image2.Name().c_str());
  EXPECT_TRUE(ExistsDir(output_path / stereo_pair_name));
  EXPECT_TRUE(ExistsFile(output_path / stereo_pair_name / image1.Name()));
  EXPECT_TRUE(ExistsFile(output_path / stereo_pair_name / image2.Name()));
}

}  // namespace
}  // namespace colmap
