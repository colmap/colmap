// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/reconstruction_io.h"

#include "colmap/scene/synthetic.h"
#include "colmap/util/testing.h"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <locale>
#include <sstream>
#include <stdexcept>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

struct ReaderWriter {
  virtual ~ReaderWriter() = default;

  virtual void ReadRigs(Reconstruction& reconstruction) = 0;
  virtual void ReadCameras(Reconstruction& reconstruction) = 0;
  virtual void ReadFrames(Reconstruction& reconstruction) = 0;
  virtual void ReadImages(Reconstruction& reconstruction) = 0;
  virtual void ReadPoints3D(Reconstruction& reconstruction) = 0;

  virtual void WriteRigs(const Reconstruction& reconstruction) = 0;
  virtual void WriteCameras(const Reconstruction& reconstruction) = 0;
  virtual void WriteFrames(const Reconstruction& reconstruction) = 0;
  virtual void WriteImages(const Reconstruction& reconstruction) = 0;
  virtual void WritePoints3D(const Reconstruction& reconstruction) = 0;

  virtual std::string RigsStr() const = 0;
  virtual std::string CamerasStr() const = 0;
  virtual std::string FramesStr() const = 0;
  virtual std::string ImagesStr() const = 0;
  virtual std::string Points3DStr() const = 0;
};

struct ReaderWriterTextStringStream : public ReaderWriter {
  void ReadRigs(Reconstruction& reconstruction) override {
    ReadRigsText(reconstruction, rigs_stream_);
  }
  void ReadCameras(Reconstruction& reconstruction) override {
    ReadCamerasText(reconstruction, cameras_stream_);
  }
  void ReadFrames(Reconstruction& reconstruction) override {
    ReadFramesText(reconstruction, frames_stream_);
  }
  void ReadImages(Reconstruction& reconstruction) override {
    ReadImagesText(reconstruction, images_stream_);
  }
  void ReadPoints3D(Reconstruction& reconstruction) override {
    ReadPoints3DText(reconstruction, points3D_stream_);
  }

  void WriteRigs(const Reconstruction& reconstruction) override {
    WriteRigsText(reconstruction, rigs_stream_);
  }
  void WriteCameras(const Reconstruction& reconstruction) override {
    WriteCamerasText(reconstruction, cameras_stream_);
  }
  void WriteFrames(const Reconstruction& reconstruction) override {
    WriteFramesText(reconstruction, frames_stream_);
  }
  void WriteImages(const Reconstruction& reconstruction) override {
    WriteImagesText(reconstruction, images_stream_);
  }
  void WritePoints3D(const Reconstruction& reconstruction) override {
    WritePoints3DText(reconstruction, points3D_stream_);
  }

  virtual std::string RigsStr() const override { return rigs_stream_.str(); }
  virtual std::string CamerasStr() const override {
    return cameras_stream_.str();
  }
  virtual std::string FramesStr() const override {
    return frames_stream_.str();
  }
  virtual std::string ImagesStr() const override {
    return images_stream_.str();
  }
  virtual std::string Points3DStr() const override {
    return points3D_stream_.str();
  }

 private:
  std::stringstream rigs_stream_;
  std::stringstream cameras_stream_;
  std::stringstream frames_stream_;
  std::stringstream images_stream_;
  std::stringstream points3D_stream_;
};

struct ReaderWriterBinaryStringStream : public ReaderWriter {
  void ReadRigs(Reconstruction& reconstruction) override {
    ReadRigsBinary(reconstruction, rigs_stream_);
  }
  void ReadCameras(Reconstruction& reconstruction) override {
    ReadCamerasBinary(reconstruction, cameras_stream_);
  }
  void ReadImages(Reconstruction& reconstruction) override {
    ReadImagesBinary(reconstruction, images_stream_);
  }
  void ReadFrames(Reconstruction& reconstruction) override {
    ReadFramesBinary(reconstruction, frames_stream_);
  }
  void ReadPoints3D(Reconstruction& reconstruction) override {
    ReadPoints3DBinary(reconstruction, points3D_stream_);
  }

  void WriteRigs(const Reconstruction& reconstruction) override {
    WriteRigsBinary(reconstruction, rigs_stream_);
  }
  void WriteCameras(const Reconstruction& reconstruction) override {
    WriteCamerasBinary(reconstruction, cameras_stream_);
  }
  void WriteFrames(const Reconstruction& reconstruction) override {
    WriteFramesBinary(reconstruction, frames_stream_);
  }
  void WriteImages(const Reconstruction& reconstruction) override {
    WriteImagesBinary(reconstruction, images_stream_);
  }
  void WritePoints3D(const Reconstruction& reconstruction) override {
    WritePoints3DBinary(reconstruction, points3D_stream_);
  }

  virtual std::string RigsStr() const override { return rigs_stream_.str(); }
  virtual std::string CamerasStr() const override {
    return cameras_stream_.str();
  }
  virtual std::string FramesStr() const override {
    return frames_stream_.str();
  }
  virtual std::string ImagesStr() const override {
    return images_stream_.str();
  }
  virtual std::string Points3DStr() const override {
    return points3D_stream_.str();
  }

 private:
  std::stringstream rigs_stream_;
  std::stringstream cameras_stream_;
  std::stringstream frames_stream_;
  std::stringstream images_stream_;
  std::stringstream points3D_stream_;
};

std::string ReadFileAsString(const std::filesystem::path& path) {
  std::fstream file(path);
  THROW_CHECK(file.good());
  std::stringstream buf;
  buf << file.rdbuf();
  return buf.str();
}

struct ReaderWriterFileStream : public ReaderWriter {
  explicit ReaderWriterFileStream(const std::string& ext)
      : test_dir_(CreateTestDir()),
        rigs_path_(test_dir_ / ("rigs." + ext)),
        cameras_path_(test_dir_ / ("cameras." + ext)),
        frames_path_(test_dir_ / ("frames." + ext)),
        images_path_(test_dir_ / ("images." + ext)),
        points3D_path_(test_dir_ / ("points3D." + ext)) {}

  virtual std::string RigsStr() const override {
    return ReadFileAsString(rigs_path_);
  }
  virtual std::string CamerasStr() const override {
    return ReadFileAsString(cameras_path_);
  }
  virtual std::string FramesStr() const override {
    return ReadFileAsString(frames_path_);
  }
  virtual std::string ImagesStr() const override {
    return ReadFileAsString(images_path_);
  }
  virtual std::string Points3DStr() const override {
    return ReadFileAsString(points3D_path_);
  }

 protected:
  const std::filesystem::path test_dir_;
  const std::filesystem::path rigs_path_;
  const std::filesystem::path cameras_path_;
  const std::filesystem::path frames_path_;
  const std::filesystem::path images_path_;
  const std::filesystem::path points3D_path_;
};

struct ReaderWriterTextFileStream : public ReaderWriterFileStream {
  ReaderWriterTextFileStream() : ReaderWriterFileStream("txt") {}

  void ReadRigs(Reconstruction& reconstruction) override {
    ReadRigsText(reconstruction, rigs_path_);
  }
  void ReadCameras(Reconstruction& reconstruction) override {
    ReadCamerasText(reconstruction, cameras_path_);
  }
  void ReadFrames(Reconstruction& reconstruction) override {
    ReadFramesText(reconstruction, frames_path_);
  }
  void ReadImages(Reconstruction& reconstruction) override {
    ReadImagesText(reconstruction, images_path_);
  }
  void ReadPoints3D(Reconstruction& reconstruction) override {
    ReadPoints3DText(reconstruction, points3D_path_);
  }

  void WriteRigs(const Reconstruction& reconstruction) override {
    WriteRigsText(reconstruction, rigs_path_);
  }
  void WriteCameras(const Reconstruction& reconstruction) override {
    WriteCamerasText(reconstruction, cameras_path_);
  }
  void WriteFrames(const Reconstruction& reconstruction) override {
    WriteFramesText(reconstruction, frames_path_);
  }
  void WriteImages(const Reconstruction& reconstruction) override {
    WriteImagesText(reconstruction, images_path_);
  }
  void WritePoints3D(const Reconstruction& reconstruction) override {
    WritePoints3DText(reconstruction, points3D_path_);
  }
};

struct ReaderWriterBinaryFileStream : public ReaderWriterFileStream {
  ReaderWriterBinaryFileStream() : ReaderWriterFileStream("bin") {}

  void ReadRigs(Reconstruction& reconstruction) override {
    ReadRigsBinary(reconstruction, rigs_path_);
  }
  void ReadCameras(Reconstruction& reconstruction) override {
    ReadCamerasBinary(reconstruction, cameras_path_);
  }
  void ReadFrames(Reconstruction& reconstruction) override {
    ReadFramesBinary(reconstruction, frames_path_);
  }
  void ReadImages(Reconstruction& reconstruction) override {
    ReadImagesBinary(reconstruction, images_path_);
  }
  void ReadPoints3D(Reconstruction& reconstruction) override {
    ReadPoints3DBinary(reconstruction, points3D_path_);
  }

  void WriteRigs(const Reconstruction& reconstruction) override {
    WriteRigsBinary(reconstruction, rigs_path_);
  }
  void WriteCameras(const Reconstruction& reconstruction) override {
    WriteCamerasBinary(reconstruction, cameras_path_);
  }
  void WriteFrames(const Reconstruction& reconstruction) override {
    WriteFramesBinary(reconstruction, frames_path_);
  }
  void WriteImages(const Reconstruction& reconstruction) override {
    WriteImagesBinary(reconstruction, images_path_);
  }
  void WritePoints3D(const Reconstruction& reconstruction) override {
    WritePoints3DBinary(reconstruction, points3D_path_);
  }
};

class ParameterizedReaderWriterTests
    : public ::testing::TestWithParam<
          std::function<std::unique_ptr<ReaderWriter>()>> {};

TEST_P(ParameterizedReaderWriterTests, Roundtrip) {
  std::unique_ptr<ReaderWriter> reader_writer = GetParam()();

  Reconstruction orig;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 4;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 321;
  SynthesizeDataset(synthetic_dataset_options, &orig);

  reader_writer->WriteRigs(orig);
  EXPECT_FALSE(reader_writer->RigsStr().empty());

  reader_writer->WriteCameras(orig);
  EXPECT_FALSE(reader_writer->CamerasStr().empty());

  reader_writer->WriteFrames(orig);
  EXPECT_FALSE(reader_writer->FramesStr().empty());

  reader_writer->WriteImages(orig);
  EXPECT_FALSE(reader_writer->ImagesStr().empty());

  reader_writer->WritePoints3D(orig);
  EXPECT_FALSE(reader_writer->Points3DStr().empty());

  Reconstruction test;
  reader_writer->ReadCameras(test);
  EXPECT_EQ(orig.Cameras(), test.Cameras());
  reader_writer->ReadRigs(test);
  EXPECT_EQ(orig.Rigs(), test.Rigs());
  reader_writer->ReadFrames(test);
  EXPECT_EQ(orig.Frames(), test.Frames());
  reader_writer->ReadImages(test);
  EXPECT_EQ(orig.Images(), test.Images());
  reader_writer->ReadPoints3D(test);
  EXPECT_EQ(orig.Points3D(), test.Points3D());
}

TEST_P(ParameterizedReaderWriterTests, LegacyWithoutRigsAndFrames) {
  std::unique_ptr<ReaderWriter> reader_writer = GetParam()();

  Reconstruction orig;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 5;
  synthetic_dataset_options.num_points3D = 321;
  SynthesizeDataset(synthetic_dataset_options, &orig);

  reader_writer->WriteCameras(orig);
  EXPECT_FALSE(reader_writer->CamerasStr().empty());

  reader_writer->WriteImages(orig);
  EXPECT_FALSE(reader_writer->ImagesStr().empty());

  reader_writer->WritePoints3D(orig);
  EXPECT_FALSE(reader_writer->Points3DStr().empty());

  Reconstruction test;
  reader_writer->ReadCameras(test);
  EXPECT_EQ(orig.Cameras(), test.Cameras());
  reader_writer->ReadImages(test);
  EXPECT_EQ(orig.Rigs(), test.Rigs());
  EXPECT_EQ(orig.Frames(), test.Frames());
  EXPECT_EQ(orig.Images(), test.Images());
  reader_writer->ReadPoints3D(test);
  EXPECT_EQ(orig.Points3D(), test.Points3D());
}

TEST_P(ParameterizedReaderWriterTests, RoundtripImageNamesWithWhitespace) {
  std::unique_ptr<ReaderWriter> reader_writer = GetParam()();

  Reconstruction orig;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 10;
  SynthesizeDataset(synthetic_dataset_options, &orig);

  const std::vector<std::string> names = {
      "image (1).jpg", "sub dir/image  2.jpg", "image3.jpg"};
  const std::vector<image_t> image_ids = orig.RegImageIds();
  ASSERT_EQ(image_ids.size(), names.size());
  for (size_t i = 0; i < names.size(); ++i) {
    orig.Image(image_ids[i]).SetName(names[i]);
  }

  reader_writer->WriteRigs(orig);
  reader_writer->WriteCameras(orig);
  reader_writer->WriteFrames(orig);
  reader_writer->WriteImages(orig);

  Reconstruction test;
  reader_writer->ReadCameras(test);
  reader_writer->ReadRigs(test);
  reader_writer->ReadFrames(test);
  reader_writer->ReadImages(test);
  EXPECT_EQ(orig.Images(), test.Images());
}

TEST(ReconstructionBinary, ReadImagesRejectsUnterminatedNames) {
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 1;
  Reconstruction original;
  SynthesizeDataset(options, &original);
  const std::string name = "binary_image_name.png";
  original.Image(original.RegImageIds().front()).SetName(name);

  ReaderWriterBinaryStringStream reader_writer;
  reader_writer.WriteCameras(original);
  reader_writer.WriteRigs(original);
  reader_writer.WriteFrames(original);
  reader_writer.WriteImages(original);
  Reconstruction reconstruction;
  reader_writer.ReadCameras(reconstruction);
  reader_writer.ReadRigs(reconstruction);
  reader_writer.ReadFrames(reconstruction);

  const std::string bytes = reader_writer.ImagesStr();
  const size_t offset = bytes.find(name);
  ASSERT_NE(offset, std::string::npos);
  std::istringstream stream(bytes.substr(0, offset + name.size()));
  EXPECT_THAT([&] { ReadImagesBinary(reconstruction, stream); },
              testing::ThrowsMessage<std::invalid_argument>(
                  testing::HasSubstr("Image name must be null-terminated")));
  EXPECT_EQ(reconstruction.NumImages(), 0);
}

INSTANTIATE_TEST_SUITE_P(
    ReaderWriterTests,
    ParameterizedReaderWriterTests,
    ::testing::Values(
        []() { return std::make_unique<ReaderWriterTextStringStream>(); },
        []() { return std::make_unique<ReaderWriterBinaryStringStream>(); },
        []() { return std::make_unique<ReaderWriterTextFileStream>(); },
        []() { return std::make_unique<ReaderWriterBinaryFileStream>(); }));

TEST(ExportNVM, Nominal) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 10;
  synthetic_dataset_options.camera_model_id = SimpleRadialCameraModel::model_id;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  const auto nvm_path = test_dir / "export.nvm";

  EXPECT_TRUE(ExportNVM(reconstruction, nvm_path));
  EXPECT_TRUE(std::filesystem::exists(nvm_path));
}

TEST(ExportNVM, UnsupportedCameraModel) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 5;
  synthetic_dataset_options.camera_model_id = FullOpenCVCameraModel::model_id;
  synthetic_dataset_options.camera_params = {
      1280, 1280, 512, 384, 0.05, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  const auto nvm_path = test_dir / "export.nvm";

  EXPECT_FALSE(ExportNVM(reconstruction, nvm_path));
}

TEST(ExportNVM, FeatureCoordinatesRelativeToImageCenter) {
  Reconstruction reconstruction;
  Camera camera = Camera::CreateFromModelId(
      1, SimplePinholeCameraModel::model_id, 700, 640, 481);
  // The NVM origin is the image center, not the principal point.
  camera.SetPrincipalPointX(300);
  camera.SetPrincipalPointY(260);
  reconstruction.AddCameraWithTrivialRig(camera);
  Image image;
  image.SetImageId(1);
  image.SetCameraId(1);
  image.SetName("1.jpg");
  image.SetPoints2D({Eigen::Vector2d(350, 220.5)});
  reconstruction.AddImageWithTrivialFrame(image, Rigid3d());
  Track track;
  track.AddElement(1, 0);
  reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 5), track);

  const auto nvm_path = CreateTestDir() / "export.nvm";
  ASSERT_TRUE(ExportNVM(reconstruction, nvm_path));
  std::ifstream file(nvm_path);
  const std::vector<std::string> tokens{
      std::istream_iterator<std::string>(file), {}};
  ASSERT_GE(tokens.size(), 2);
  EXPECT_EQ(std::stod(tokens[tokens.size() - 2]), 30);
  EXPECT_EQ(std::stod(tokens[tokens.size() - 1]), -20);
}

TEST(ExportCam, Nominal) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 10;
  synthetic_dataset_options.camera_model_id = SimpleRadialCameraModel::model_id;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();

  EXPECT_TRUE(ExportCam(reconstruction, test_dir));

  int num_cam_files = 0;
  for (const auto& entry : std::filesystem::directory_iterator(test_dir)) {
    if (entry.path().extension() == ".cam") {
      num_cam_files++;
    }
  }
  EXPECT_EQ(num_cam_files, reconstruction.NumRegImages());
}

TEST(ExportCam, UnsupportedCameraModel) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 5;
  synthetic_dataset_options.camera_model_id = FullOpenCVCameraModel::model_id;
  synthetic_dataset_options.camera_params = {
      1280, 1280, 512, 384, 0.05, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();

  EXPECT_FALSE(ExportCam(reconstruction, test_dir));
}

TEST(ExportRecon3D, Nominal) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 15;
  synthetic_dataset_options.camera_model_id = SimpleRadialCameraModel::model_id;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();

  EXPECT_TRUE(ExportRecon3D(reconstruction, test_dir));

  const std::filesystem::path recon_dir = test_dir / "Recon";
  EXPECT_TRUE(std::filesystem::exists(recon_dir / "synth_0.out"));
  EXPECT_TRUE(std::filesystem::exists(recon_dir / "urd-images.txt"));
  EXPECT_TRUE(std::filesystem::exists(recon_dir / "imagemap_0.txt"));
}

TEST(ExportRecon3D, UnsupportedCameraModel) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 5;
  synthetic_dataset_options.camera_model_id = FullOpenCVCameraModel::model_id;
  synthetic_dataset_options.camera_params = {
      1280, 1280, 512, 384, 0.05, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();

  EXPECT_FALSE(ExportRecon3D(reconstruction, test_dir));
}

TEST(ExportBundler, Nominal) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 20;
  synthetic_dataset_options.camera_model_id = SimpleRadialCameraModel::model_id;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  const auto bundler_path = test_dir / "bundle.out";
  const auto list_path = test_dir / "list.txt";

  EXPECT_TRUE(ExportBundler(reconstruction, bundler_path, list_path));
  EXPECT_TRUE(std::filesystem::exists(bundler_path));
  EXPECT_TRUE(std::filesystem::exists(list_path));
}

TEST(ExportBundler, UnsupportedCameraModel) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 1;
  synthetic_dataset_options.num_points3D = 5;
  synthetic_dataset_options.camera_model_id = FullOpenCVCameraModel::model_id;
  synthetic_dataset_options.camera_params = {
      1280, 1280, 512, 384, 0.05, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  const auto bundler_path = test_dir / "bundle.out";
  const auto list_path = test_dir / "list.txt";

  EXPECT_FALSE(ExportBundler(reconstruction, bundler_path, list_path, false));
}

TEST(ExportPLY, Nominal) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  const auto ply_path = test_dir / "points.ply";

  ExportPLY(reconstruction, ply_path);
  EXPECT_TRUE(std::filesystem::exists(ply_path));
  EXPECT_GT(std::filesystem::file_size(ply_path), 0);
}

TEST(ExportVRML, Nominal) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 25;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  const auto images_path = test_dir / "images.wrl";
  const auto points3D_path = test_dir / "points3D.wrl";
  const double image_scale = 1.0;
  const Eigen::Vector3d image_rgb(1.0, 0.0, 0.0);

  ExportVRML(
      reconstruction, images_path, points3D_path, image_scale, image_rgb);
  EXPECT_TRUE(std::filesystem::exists(images_path));
  EXPECT_TRUE(std::filesystem::exists(points3D_path));
  EXPECT_THAT(ReadFileAsString(images_path),
              testing::StartsWith("#VRML V2.0 utf8\n"));
}

// Custom numpunct facet that uses comma as decimal separator, for testing
// locale independence without requiring a specific system locale.
struct CommaDecimalFacet : std::numpunct<char> {
 protected:
  char do_decimal_point() const override { return ','; }
};

TEST(TextIO, LocaleIndependentRoundtrip) {
  // Set global locale to use comma as decimal separator.
  const std::locale original_locale = std::locale::global(
      std::locale(std::locale::classic(), new CommaDecimalFacet));

  // Verify that the locale is used correctly.
  std::stringstream ss;
  ss << 1.23;
  EXPECT_EQ(ss.str(), "1,23");

  Reconstruction orig;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 2;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &orig);

  // Write under comma-decimal locale.
  ReaderWriterTextStringStream rw;
  rw.WriteRigs(orig);
  rw.WriteCameras(orig);
  rw.WriteFrames(orig);
  rw.WriteImages(orig);
  rw.WritePoints3D(orig);

  // Verify written float data uses dot, not comma, as decimal separator.
  // Check a data line (skip comment lines starting with '#').
  {
    std::istringstream iss(rw.CamerasStr());
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line[0] != '#') {
        EXPECT_THAT(line, testing::HasSubstr("."));
        EXPECT_THAT(line, testing::Not(testing::HasSubstr(",")));
      }
    }
  }

  // Read back under comma-decimal locale.
  Reconstruction test;
  rw.ReadCameras(test);
  EXPECT_EQ(orig.Cameras(), test.Cameras());
  rw.ReadRigs(test);
  EXPECT_EQ(orig.Rigs(), test.Rigs());
  rw.ReadFrames(test);
  EXPECT_EQ(orig.Frames(), test.Frames());
  rw.ReadImages(test);
  EXPECT_EQ(orig.Images(), test.Images());
  rw.ReadPoints3D(test);
  EXPECT_EQ(orig.Points3D(), test.Points3D());

  // Restore original locale.
  std::locale::global(original_locale);
}

}  // namespace
}  // namespace colmap
