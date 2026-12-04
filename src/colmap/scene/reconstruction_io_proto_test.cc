// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/reconstruction_io_proto.h"

#include "colmap/scene/synthetic.h"
#include "colmap/sensor/models.h"
#include "colmap/util/testing.h"

#include <algorithm>
#include <filesystem>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(ReconstructionProto, RoundtripStream) {
  Reconstruction orig;
  SyntheticDatasetOptions options;
  options.num_rigs = 3;
  options.num_cameras_per_rig = 4;
  options.num_frames_per_rig = 5;
  options.num_points3D = 321;
  SynthesizeDataset(options, &orig);

  // Set non-default CameraSource values to verify they are preserved.
  const std::vector<CameraSource> sources = {
      CameraSource::UNKNOWN,
      CameraSource::USER,
      CameraSource::GUESS,
      CameraSource::EXIF,
      CameraSource::SINGLE_VIEW,
      CameraSource::VIEW_GRAPH,
  };
  size_t idx = 0;
  for (const auto& [camera_id, _] : orig.Cameras()) {
    orig.Camera(camera_id).source = sources[idx % sources.size()];
    ++idx;
  }

  // Add an uncalibrated non-ref sensor (sensor_from_rig = std::nullopt) and
  // an IMU sensor on a new rig, plus an unposed frame and unregistered image.
  const camera_t extra_cam_id = 1000;
  Camera extra_cam = Camera::CreateFromModelId(extra_cam_id,
                                               CameraModelId::kOpenCV,
                                               800.0,
                                               640,
                                               480,
                                               CameraSource::EXIF);
  orig.AddCamera(extra_cam);

  const camera_t uncal_cam_id = 1001;
  Camera uncal_cam = Camera::CreateFromModelId(uncal_cam_id,
                                               CameraModelId::kPinhole,
                                               500.0,
                                               640,
                                               480,
                                               CameraSource::USER);
  orig.AddCamera(uncal_cam);

  Rig extra_rig;
  extra_rig.SetRigId(1000);
  extra_rig.AddRefSensor(extra_cam.SensorId());
  extra_rig.AddSensor(uncal_cam.SensorId(), std::nullopt);
  extra_rig.AddSensor(
      sensor_t(SensorType::IMU, 42),
      Rigid3d(Eigen::Quaterniond::Identity(), Eigen::Vector3d(0.1, -0.2, 0.3)));
  orig.AddRig(extra_rig);

  Frame unposed_frame;
  unposed_frame.SetFrameId(1000);
  unposed_frame.SetRigId(1000);
  unposed_frame.AddDataId(data_t(extra_cam.SensorId(), 1000));
  unposed_frame.AddDataId(data_t(sensor_t(SensorType::IMU, 42), 9999));
  orig.AddFrame(unposed_frame);

  Image unreg_image;
  unreg_image.SetImageId(1000);
  unreg_image.SetCameraId(extra_cam_id);
  unreg_image.SetFrameId(1000);
  unreg_image.SetName("sub dir/unregistered (1).jpg");
  unreg_image.SetPoints2D(
      {Eigen::Vector2d(10.5, 20.25), Eigen::Vector2d(30.75, 40.125)});
  orig.AddImage(unreg_image);

  // Add an empty rig (NumSensors() == 0).
  Rig empty_rig;
  empty_rig.SetRigId(1001);
  orig.AddRig(empty_rig);

  // Add a 3D point with point3D_id == 0 (tests Edition 2024 explicit presence
  // on Point2D.point3d_id) and unset error (-1.0, !HasError()).
  Point3D zero_id_point;
  zero_id_point.xyz = Eigen::Vector3d(1.0, 2.0, 3.0);
  zero_id_point.color = Eigen::Vector3ub(10, 20, 30);
  zero_id_point.track.AddElement(1000, 0);
  ASSERT_FALSE(zero_id_point.HasError());
  orig.AddPoint3D(0, zero_id_point);

  ASSERT_TRUE(orig.IsValid());

  std::stringstream meta_stream;
  std::stringstream images_stream;
  std::stringstream points3D_stream;
  WriteReconstructionMetaProto(orig, meta_stream);
  WriteImagesProto(orig, images_stream);
  WritePoints3DProto(orig, points3D_stream);

  EXPECT_FALSE(meta_stream.str().empty());
  EXPECT_FALSE(images_stream.str().empty());
  EXPECT_FALSE(points3D_stream.str().empty());

  Reconstruction loaded;
  ReadReconstructionMetaProto(loaded, meta_stream);
  ReadImagesProto(loaded, images_stream);
  ReadPoints3DProto(loaded, points3D_stream);

  EXPECT_TRUE(loaded.IsValid());
  EXPECT_EQ(orig.Cameras(), loaded.Cameras());
  EXPECT_EQ(orig.Rigs(), loaded.Rigs());
  EXPECT_EQ(orig.Frames(), loaded.Frames());
  EXPECT_EQ(orig.Images(), loaded.Images());
  EXPECT_EQ(orig.Points3D(), loaded.Points3D());
  EXPECT_FALSE(loaded.Frame(1000).HasPose());
  EXPECT_FALSE(loaded.Image(1000).HasPose());
  EXPECT_FALSE(loaded.Rig(1000).HasSensorFromRig(uncal_cam.SensorId()));
  EXPECT_EQ(loaded.Rig(1001).NumSensors(), 0);
  EXPECT_TRUE(loaded.ExistsPoint3D(0));
  EXPECT_FALSE(loaded.Point3D(0).HasError());
  EXPECT_EQ(loaded.Image(1000).Point2D(0).point3D_id, 0u);
  EXPECT_FALSE(loaded.Image(1000).Point2D(1).HasPoint3D());
}

TEST(ReconstructionProto, RoundtripFilesAndSkipPoints3D) {
  Reconstruction orig;
  SyntheticDatasetOptions options;
  options.num_rigs = 2;
  options.num_cameras_per_rig = 2;
  options.num_frames_per_rig = 4;
  options.num_points3D = 128;
  SynthesizeDataset(options, &orig);

  const auto test_dir = CreateTestDir();
  const auto meta_path = test_dir / "reconstruction.pb";
  const auto images_path = test_dir / "images.pb";
  const auto points3D_path = test_dir / "points3D.pb";

  WriteReconstructionMetaProto(orig, meta_path);
  WriteImagesProto(orig, images_path);
  WritePoints3DProto(orig, points3D_path);

  // Full load.
  Reconstruction full;
  ReadReconstructionMetaProto(full, meta_path);
  ReadImagesProto(full, images_path);
  ReadPoints3DProto(full, points3D_path);
  EXPECT_TRUE(full.IsValid());
  EXPECT_EQ(orig.Cameras(), full.Cameras());
  EXPECT_EQ(orig.Rigs(), full.Rigs());
  EXPECT_EQ(orig.Frames(), full.Frames());
  EXPECT_EQ(orig.Images(), full.Images());
  EXPECT_EQ(orig.Points3D(), full.Points3D());

  // Load skipping 3D points: Check() must remain valid (no dangling
  // point3D_ids).
  Reconstruction without_points;
  ReadReconstructionMetaProto(without_points, meta_path);
  ReadImagesProto(without_points, images_path, /*read_point3D_ids=*/false);
  EXPECT_TRUE(without_points.IsValid());
  EXPECT_EQ(without_points.NumPoints3D(), 0);
  EXPECT_EQ(without_points.NumImages(), orig.NumImages());
  for (const auto& [image_id, image] : without_points.Images()) {
    EXPECT_EQ(image.NumPoints3D(), 0);
    EXPECT_EQ(image.NumPoints2D(), orig.Image(image_id).NumPoints2D());
  }
}

TEST(ReconstructionProto, AllCameraModelsRoundtrip) {
  Reconstruction orig;
  camera_t next_id = 1;

#define CAMERA_MODEL_CASE(CameraModel)                                        \
  {                                                                           \
    Camera cam = Camera::CreateFromModelId(                                   \
        next_id, CameraModel::model_id, 500.0, 640, 480, CameraSource::EXIF); \
    ASSERT_TRUE(cam.VerifyParams());                                          \
    orig.AddCameraWithTrivialRig(cam);                                        \
    ++next_id;                                                                \
  }
  CAMERA_MODEL_CASES
#undef CAMERA_MODEL_CASE

  std::stringstream meta_stream;
  WriteReconstructionMetaProto(orig, meta_stream);

  Reconstruction loaded;
  ReadReconstructionMetaProto(loaded, meta_stream);
  EXPECT_EQ(orig.Cameras(), loaded.Cameras());
  EXPECT_EQ(orig.Rigs(), loaded.Rigs());
}

TEST(ReconstructionProto, EmptyReconstruction) {
  Reconstruction orig;
  std::stringstream meta_stream;
  std::stringstream images_stream;
  std::stringstream points3D_stream;

  WriteReconstructionMetaProto(orig, meta_stream);
  WriteImagesProto(orig, images_stream);
  WritePoints3DProto(orig, points3D_stream);

  Reconstruction loaded;
  ReadReconstructionMetaProto(loaded, meta_stream);
  ReadImagesProto(loaded, images_stream);
  ReadPoints3DProto(loaded, points3D_stream);
  EXPECT_TRUE(loaded.IsValid());
  EXPECT_EQ(loaded.NumCameras(), 0);
  EXPECT_EQ(loaded.NumRigs(), 0);
  EXPECT_EQ(loaded.NumFrames(), 0);
  EXPECT_EQ(loaded.NumImages(), 0);
  EXPECT_EQ(loaded.NumPoints3D(), 0);
}

TEST(ReconstructionProto, DeterministicOutput) {
  Reconstruction orig;
  SyntheticDatasetOptions options;
  options.num_rigs = 2;
  options.num_cameras_per_rig = 3;
  options.num_frames_per_rig = 4;
  options.num_points3D = 100;
  SynthesizeDataset(options, &orig);

  // Build a logically identical reconstruction by inserting every entity in
  // reverse ID order so hash-map bucket iteration differs from `orig`.
  Reconstruction reversed;
  std::vector<camera_t> cam_ids;
  for (const auto& [id, _] : orig.Cameras()) {
    cam_ids.push_back(id);
  }
  std::sort(cam_ids.rbegin(), cam_ids.rend());
  for (const camera_t id : cam_ids) {
    reversed.AddCamera(orig.Camera(id));
  }

  std::vector<rig_t> rig_ids;
  for (const auto& [id, _] : orig.Rigs()) {
    rig_ids.push_back(id);
  }
  std::sort(rig_ids.rbegin(), rig_ids.rend());
  for (const rig_t id : rig_ids) {
    reversed.AddRig(orig.Rig(id));
  }

  std::vector<frame_t> frame_ids;
  for (const auto& [id, _] : orig.Frames()) {
    frame_ids.push_back(id);
  }
  std::sort(frame_ids.rbegin(), frame_ids.rend());
  for (const frame_t id : frame_ids) {
    Frame frame;
    const Frame& src = orig.Frame(id);
    frame.SetFrameId(src.FrameId());
    frame.SetRigId(src.RigId());
    if (src.HasPose()) {
      frame.SetRigFromWorld(src.RigFromWorld());
    }
    for (const data_t& data_id : src.DataIds()) {
      frame.AddDataId(data_id);
    }
    reversed.AddFrame(std::move(frame));
  }

  std::vector<image_t> image_ids;
  for (const auto& [id, _] : orig.Images()) {
    image_ids.push_back(id);
  }
  std::sort(image_ids.rbegin(), image_ids.rend());
  for (const image_t id : image_ids) {
    Image img;
    const Image& src = orig.Image(id);
    img.SetImageId(src.ImageId());
    img.SetCameraId(src.CameraId());
    img.SetFrameId(src.FrameId());
    img.SetName(src.Name());
    img.SetPoints2D(src.Points2D());
    reversed.AddImage(std::move(img));
  }

  std::vector<point3D_t> point3D_ids;
  for (const auto& [id, _] : orig.Points3D()) {
    point3D_ids.push_back(id);
  }
  std::sort(point3D_ids.rbegin(), point3D_ids.rend());
  for (const point3D_t id : point3D_ids) {
    reversed.AddPoint3D(id, orig.Point3D(id));
  }

  std::stringstream meta1, meta2, imgs1, imgs2, pts1, pts2;
  WriteReconstructionMetaProto(orig, meta1);
  WriteReconstructionMetaProto(reversed, meta2);
  WriteImagesProto(orig, imgs1);
  WriteImagesProto(reversed, imgs2);
  WritePoints3DProto(orig, pts1);
  WritePoints3DProto(reversed, pts2);

  EXPECT_EQ(meta1.str(), meta2.str());
  EXPECT_EQ(imgs1.str(), imgs2.str());
  EXPECT_EQ(pts1.str(), pts2.str());
}

TEST(ReconstructionProto, RejectsTruncatedDelimitedStreams) {
  Reconstruction orig;
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 3;
  options.num_points3D = 20;
  SynthesizeDataset(options, &orig);

  std::stringstream meta_stream;
  std::stringstream images_stream;
  std::stringstream points3D_stream;
  WriteReconstructionMetaProto(orig, meta_stream);
  WriteImagesProto(orig, images_stream);
  WritePoints3DProto(orig, points3D_stream);

  // Truncate images stream inside the final record.
  {
    const std::string full = images_stream.str();
    ASSERT_GT(full.size(), 1u);
    std::stringstream meta_copy(meta_stream.str());
    std::stringstream truncated_images(full.substr(0, full.size() - 1));
    Reconstruction loaded;
    ReadReconstructionMetaProto(loaded, meta_copy);
    EXPECT_THROW(ReadImagesProto(loaded, truncated_images),
                 std::invalid_argument);
  }

  // Truncate points3D stream inside the final record.
  {
    const std::string full = points3D_stream.str();
    ASSERT_GT(full.size(), 1u);
    std::stringstream meta_copy(meta_stream.str());
    std::stringstream images_copy(images_stream.str());
    std::stringstream truncated_pts(full.substr(0, full.size() - 1));
    Reconstruction loaded;
    ReadReconstructionMetaProto(loaded, meta_copy);
    ReadImagesProto(loaded, images_copy);
    EXPECT_THROW(ReadPoints3DProto(loaded, truncated_pts),
                 std::invalid_argument);
  }
}

TEST(ReconstructionProto, RejectsCorruptMetaAndUnsupportedVersion) {
  // Empty stream has format_version == 0 != 1.
  {
    std::stringstream empty_stream;
    Reconstruction loaded;
    EXPECT_THROW(ReadReconstructionMetaProto(loaded, empty_stream),
                 std::invalid_argument);
  }

  // Valid protobuf with unsupported non-zero format_version = 2 (field 1,
  // varint 2).
  {
    std::stringstream future_version_stream(std::string("\x08\x02", 2));
    Reconstruction loaded;
    EXPECT_THROW(ReadReconstructionMetaProto(loaded, future_version_stream),
                 std::invalid_argument);
  }

  // Garbage wire bytes.
  {
    std::stringstream bad_stream(
        "\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\x01");
    Reconstruction loaded;
    EXPECT_THROW(ReadReconstructionMetaProto(loaded, bad_stream),
                 std::invalid_argument);
  }
}

TEST(ReconstructionProto, RejectsOutOfRangePoint3DColor) {
  // Length-delimited Point3D with point3d_id=1, empty xyz={}, color={r=256}:
  //   0x08 0x01                 : field 1 (point3d_id) = 1
  //   0x12 0x00                 : field 2 (xyz) = {}
  //   0x1a 0x03 0x08 0x80 0x02  : field 3 (color) = { field 1 (r) = 256 }
  const std::string record("\x08\x01\x12\x00\x1a\x03\x08\x80\x02", 9);
  std::stringstream pts_stream(
      std::string(1, static_cast<char>(record.size())) + record);
  Reconstruction loaded;
  EXPECT_THROW(ReadPoints3DProto(loaded, pts_stream), std::invalid_argument);
}

}  // namespace
}  // namespace colmap
