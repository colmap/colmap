// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/reconstruction.h"

#include "colmap/geometry/sim3.h"
#include "colmap/math/random_eigen.h"
#include "colmap/scene/database_cache.h"
#include "colmap/scene/database_sqlite.h"
#include "colmap/scene/reconstruction_io_text.h"
#include "colmap/scene/reconstruction_matchers.h"
#include "colmap/scene/synthetic.h"
#include "colmap/sensor/bitmap.h"
#include "colmap/sensor/models.h"
#include "colmap/util/file.h"
#include "colmap/util/ply.h"
#include "colmap/util/testing.h"

#include <sstream>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace colmap {
namespace {

void ExpectValidPtrs(const Reconstruction& reconstruction) {
  for (const auto& frame : reconstruction.Frames()) {
    EXPECT_TRUE(frame.second.HasRigPtr());
    auto& rig = reconstruction.Rig(frame.second.RigId());
    EXPECT_EQ(frame.second.RigPtr(), &rig);
  }
  for (const auto& image : reconstruction.Images()) {
    EXPECT_TRUE(image.second.HasCameraPtr());
    auto& camera = reconstruction.Camera(image.second.CameraId());
    EXPECT_EQ(image.second.CameraPtr(), &camera);
    EXPECT_TRUE(image.second.HasFramePtr());
    auto& frame = reconstruction.Frame(image.second.FrameId());
    EXPECT_EQ(image.second.FramePtr(), &frame);
  }
}

void ExpectEqualSerialization(const Reconstruction& reconstruction1,
                              const Reconstruction& reconstruction2) {
  // compare rigs
  std::stringstream stream1_rigs, stream2_rigs;
  WriteRigsText(reconstruction1, stream1_rigs);
  WriteRigsText(reconstruction2, stream2_rigs);
  EXPECT_EQ(stream1_rigs.str(), stream2_rigs.str());

  // compare cameras
  std::stringstream stream1_cameras, stream2_cameras;
  WriteCamerasText(reconstruction1, stream1_cameras);
  WriteCamerasText(reconstruction2, stream2_cameras);
  EXPECT_EQ(stream1_cameras.str(), stream2_cameras.str());

  // compare frames
  std::stringstream stream1_frames, stream2_frames;
  WriteFramesText(reconstruction1, stream1_frames);
  WriteFramesText(reconstruction2, stream2_frames);
  EXPECT_EQ(stream1_frames.str(), stream2_frames.str());

  // compare images
  std::stringstream stream1_images, stream2_images;
  WriteImagesText(reconstruction1, stream1_images);
  WriteImagesText(reconstruction2, stream2_images);
  EXPECT_EQ(stream1_images.str(), stream2_images.str());

  // compare point3ds
  std::stringstream stream1_points3D, stream2_points3D;
  WritePoints3DText(reconstruction1, stream1_points3D);
  WritePoints3DText(reconstruction2, stream2_points3D);
  EXPECT_EQ(stream1_points3D.str(), stream2_points3D.str());
}

void ExpectFinalizedFrames(Reconstruction& reconstruction) {
  for (const auto& [frame_id, _] : reconstruction.Frames()) {
    auto& frame = reconstruction.Frame(frame_id);
    EXPECT_TRUE(frame.HasFinalDataIds());
    EXPECT_ANY_THROW(frame.AddDataId(*frame.DataIds().begin()));
    EXPECT_ANY_THROW(frame.ClearDataIds());
  }
  EXPECT_EQ(reconstruction.NumRegImages(), reconstruction.RegImageIds().size());
  EXPECT_TRUE(reconstruction.IsValid());
}

void GenerateReconstruction(const image_t num_images,
                            Reconstruction* reconstruction) {
  const size_t kNumPoints2D = 10;

  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kPinhole, 1, 1, 1);
  reconstruction->AddCameraWithTrivialRig(camera);

  for (image_t image_id = 1; image_id <= num_images; ++image_id) {
    Image image;
    image.SetImageId(image_id);
    image.SetCameraId(camera.camera_id);
    image.SetName("image" + std::to_string(image_id));
    image.SetPoints2D(
        std::vector<Eigen::Vector2d>(kNumPoints2D, Eigen::Vector2d::Zero()));
    reconstruction->AddImageWithTrivialFrame(image, Rigid3d());
  }
}

TEST(Reconstruction, Empty) {
  Reconstruction reconstruction;
  EXPECT_EQ(reconstruction.NumRigs(), 0);
  EXPECT_EQ(reconstruction.NumCameras(), 0);
  EXPECT_EQ(reconstruction.NumFrames(), 0);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumImages(), 0);
  EXPECT_EQ(reconstruction.NumRegImages(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(Reconstruction, ConstructCopy) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 8;
  synthetic_dataset_options.num_points3D = 21;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  Reconstruction reconstruction_copy(reconstruction);
  EXPECT_THAT(reconstruction, ReconstructionEq(reconstruction_copy));
  ExpectEqualSerialization(reconstruction, reconstruction_copy);
  ExpectValidPtrs(reconstruction);
  ExpectValidPtrs(reconstruction_copy);
  ExpectFinalizedFrames(reconstruction_copy);
}

TEST(Reconstruction, AssignCopy) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 8;
  synthetic_dataset_options.num_points3D = 21;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  Reconstruction reconstruction_copy;
  reconstruction_copy = reconstruction;
  EXPECT_THAT(reconstruction, ReconstructionEq(reconstruction_copy));
  ExpectEqualSerialization(reconstruction, reconstruction_copy);
  ExpectValidPtrs(reconstruction);
  ExpectValidPtrs(reconstruction_copy);
  ExpectFinalizedFrames(reconstruction_copy);
}

TEST(Reconstruction, Print) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 3;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  std::ostringstream stream;
  stream << reconstruction;
  EXPECT_EQ(stream.str(),
            "Reconstruction(num_rigs=1, num_cameras=1, num_frames=2, "
            "num_reg_frames=2, num_images=2, num_points3D=3)");
}

TEST(Reconstruction, AddRig) {
  Reconstruction reconstruction;
  Rig rig;
  rig.SetRigId(1);
  const Camera camera =
      Camera::CreateFromModelId(1, SimplePinholeCameraModel::model_id, 1, 1, 1);
  rig.AddRefSensor(camera.SensorId());
  EXPECT_ANY_THROW(reconstruction.AddRig(rig));
  reconstruction.AddCamera(camera);
  reconstruction.AddRig(rig);
  EXPECT_TRUE(reconstruction.ExistsRig(rig.RigId()));
  EXPECT_EQ(reconstruction.Rig(rig.RigId()).RigId(), rig.RigId());
  EXPECT_EQ(reconstruction.Rigs().count(rig.RigId()), 1);
  EXPECT_EQ(reconstruction.Rigs().size(), 1);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumCameras(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 0);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumImages(), 0);
  EXPECT_EQ(reconstruction.NumRegImages(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(Reconstruction, AddCamera) {
  Reconstruction reconstruction;
  Camera camera =
      Camera::CreateFromModelId(1, SimplePinholeCameraModel::model_id, 1, 1, 1);
  reconstruction.AddCamera(camera);
  EXPECT_TRUE(reconstruction.ExistsCamera(camera.camera_id));
  EXPECT_EQ(reconstruction.Camera(camera.camera_id).camera_id,
            camera.camera_id);
  EXPECT_EQ(reconstruction.Cameras().count(camera.camera_id), 1);
  EXPECT_EQ(reconstruction.Cameras().size(), 1);
  EXPECT_EQ(reconstruction.NumRigs(), 0);
  EXPECT_EQ(reconstruction.NumCameras(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 0);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumImages(), 0);
  EXPECT_EQ(reconstruction.NumRegImages(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(Reconstruction, AddCameraWithTrivialRig) {
  Reconstruction reconstruction;
  Camera camera =
      Camera::CreateFromModelId(1, SimplePinholeCameraModel::model_id, 1, 1, 1);
  reconstruction.AddCameraWithTrivialRig(camera);
  EXPECT_TRUE(reconstruction.ExistsCamera(camera.camera_id));
  EXPECT_EQ(reconstruction.Camera(camera.camera_id).camera_id,
            camera.camera_id);
  EXPECT_EQ(reconstruction.Cameras().count(camera.camera_id), 1);
  EXPECT_EQ(reconstruction.Cameras().size(), 1);
  EXPECT_TRUE(reconstruction.ExistsRig(camera.camera_id));
  EXPECT_EQ(reconstruction.Rig(camera.camera_id).RigId(), camera.camera_id);
  EXPECT_EQ(reconstruction.Rig(camera.camera_id).NumSensors(), 1);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumCameras(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 0);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumImages(), 0);
  EXPECT_EQ(reconstruction.NumRegImages(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
}

TEST(Reconstruction, AddFrame) {
  Reconstruction reconstruction;
  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  reconstruction.AddCamera(camera);
  Rig rig;
  rig.SetRigId(1);
  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(rig.RigId());
  frame.AddDataId(data_t(camera.SensorId(), 1));
  try {
    reconstruction.AddFrame(frame);
  } catch (const std::exception& e) {
    EXPECT_THAT(std::string(e.what()),
                testing::HasSubstr("Rig with ID 1 does not exist"));
  }
  reconstruction.AddRig(rig);
  try {
    reconstruction.AddFrame(frame);
  } catch (const std::exception& e) {
    EXPECT_THAT(
        std::string(e.what()),
        testing::HasSubstr("Check failed: rig.HasSensor(data_id.sensor_id)"));
  }
  EXPECT_ANY_THROW(reconstruction.AddFrame(frame));
  reconstruction.Rig(frame.RigId()).AddRefSensor(camera.SensorId());
  reconstruction.AddFrame(frame);
  EXPECT_TRUE(reconstruction.ExistsFrame(1));
  EXPECT_EQ(reconstruction.Frame(1).FrameId(), 1);
  EXPECT_EQ(reconstruction.Frames().count(1), 1);
  EXPECT_EQ(reconstruction.Frames().size(), 1);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumCameras(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumImages(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  reconstruction.Frame(1).SetRigFromWorld(Rigid3d());
  reconstruction.RegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  ExpectValidPtrs(reconstruction);
}

TEST(Reconstruction, AddImageWrongFrameCorrespondence) {
  Reconstruction reconstruction;
  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  reconstruction.AddCamera(camera);
  Rig rig;
  rig.SetRigId(1);
  rig.AddRefSensor(camera.SensorId());
  reconstruction.AddRig(rig);
  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(rig.RigId());
  Image image;
  image.SetCameraId(camera.camera_id);
  image.SetImageId(1);
  image.SetFrameId(frame.FrameId());
  frame.AddDataId(image.DataId());
  reconstruction.AddFrame(frame);
  reconstruction.AddImage(image);
  image.SetImageId(2);
  EXPECT_ANY_THROW(reconstruction.AddImage(image));
}

TEST(Reconstruction, AddImage) {
  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  Rig rig;
  rig.SetRigId(1);
  rig.AddRefSensor(camera.SensorId());
  Image image;
  image.SetCameraId(camera.camera_id);
  image.SetImageId(1);
  image.SetFrameId(1);

  // Verify that adding an image fails if the frame does not exist.
  {
    Reconstruction reconstruction;
    reconstruction.AddCamera(camera);
    reconstruction.AddRig(rig);
    try {
      reconstruction.AddImage(image);
    } catch (const std::exception& e) {
      EXPECT_THAT(e.what(),
                  testing::HasSubstr("Frame with ID 1 does not exist"));
    }
  }

  // Verify that adding an image fails if the frame has no matching data id.
  {
    Reconstruction reconstruction;
    reconstruction.AddCamera(camera);
    reconstruction.AddRig(rig);
    Frame frame_without_data;
    frame_without_data.SetFrameId(1);
    frame_without_data.SetRigId(rig.RigId());
    reconstruction.AddFrame(frame_without_data);
    try {
      reconstruction.AddImage(image);
    } catch (const std::exception& e) {
      EXPECT_THAT(
          e.what(),
          testing::HasSubstr("Check failed: frame.HasDataId(image.DataId())"));
    }
  }

  // Successfully add the image when the frame has the matching data id.
  Reconstruction reconstruction;
  reconstruction.AddCamera(camera);
  reconstruction.AddRig(rig);
  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(rig.RigId());
  frame.AddDataId(image.DataId());
  reconstruction.AddFrame(frame);
  reconstruction.AddImage(image);
  EXPECT_TRUE(reconstruction.ExistsImage(1));
  EXPECT_EQ(reconstruction.Image(1).ImageId(), 1);
  EXPECT_FALSE(reconstruction.Image(1).HasPose());
  EXPECT_EQ(reconstruction.Images().count(1), 1);
  EXPECT_EQ(reconstruction.Images().size(), 1);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumCameras(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumImages(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  reconstruction.Image(1).FramePtr()->SetRigFromWorld(Rigid3d());
  reconstruction.RegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 1);
  ExpectValidPtrs(reconstruction);
}

TEST(Reconstruction, AddImageWithTrivialFrame) {
  Reconstruction reconstruction;
  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  reconstruction.AddCameraWithTrivialRig(camera);
  Image image;
  image.SetCameraId(camera.camera_id);
  image.SetImageId(1);
  reconstruction.AddImageWithTrivialFrame(image);

  EXPECT_TRUE(reconstruction.ExistsImage(1));
  EXPECT_EQ(reconstruction.Image(1).ImageId(), 1);
  EXPECT_EQ(reconstruction.Image(1).FrameId(), 1);
  EXPECT_FALSE(reconstruction.Image(1).HasPose());
  EXPECT_EQ(reconstruction.Images().count(1), 1);
  EXPECT_EQ(reconstruction.Images().size(), 1);
  EXPECT_TRUE(reconstruction.ExistsFrame(1));
  EXPECT_EQ(reconstruction.Frame(1).NumDataIds(), 1);
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumCameras(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumImages(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  reconstruction.Image(1).FramePtr()->SetRigFromWorld(Rigid3d());
  reconstruction.RegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 1);
  ExpectValidPtrs(reconstruction);
}

TEST(Reconstruction, AddImageWithTrivialFrameExistsNonTrivialRig) {
  Reconstruction reconstruction;
  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  reconstruction.AddCameraWithTrivialRig(camera);
  camera.camera_id = 2;
  reconstruction.Rig(1).AddSensor(camera.SensorId());
  THROW_CHECK_EQ(reconstruction.Rig(1).NumSensors(), 2);

  Image image;
  image.SetImageId(1);
  // The rig has multiple cameras
  image.SetCameraId(1);
  EXPECT_ANY_THROW(reconstruction.AddImageWithTrivialFrame(image));
  // No rig with id 2 found in the reconstruction
  image.SetCameraId(2);
  EXPECT_ANY_THROW(reconstruction.AddImageWithTrivialFrame(image));
}

TEST(Reconstruction, AddImageWithTrivialFrameSetCamFromWorld) {
  Reconstruction reconstruction;
  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  reconstruction.AddCameraWithTrivialRig(camera);
  Image image;
  image.SetCameraId(camera.camera_id);
  image.SetImageId(1);
  reconstruction.AddImageWithTrivialFrame(image, Rigid3d());
  EXPECT_TRUE(reconstruction.ExistsImage(1));
  EXPECT_EQ(reconstruction.Image(1).ImageId(), 1);
  EXPECT_EQ(reconstruction.Image(1).FrameId(), 1);
  EXPECT_TRUE(reconstruction.Image(1).HasPose());
  EXPECT_EQ(reconstruction.Images().count(1), 1);
  EXPECT_EQ(reconstruction.Images().size(), 1);
  EXPECT_TRUE(reconstruction.ExistsFrame(1));
  EXPECT_EQ(reconstruction.Frame(1).NumDataIds(), 1);
  EXPECT_TRUE(reconstruction.Frame(1).HasPose());
  EXPECT_EQ(reconstruction.NumRigs(), 1);
  EXPECT_EQ(reconstruction.NumCameras(), 1);
  EXPECT_EQ(reconstruction.NumFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_EQ(reconstruction.NumImages(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 1);
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  ExpectValidPtrs(reconstruction);
}

TEST(Reconstruction, RegImageIds) {
  Reconstruction reconstruction;

  const Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  reconstruction.AddCamera(camera);

  Rig rig;
  rig.SetRigId(1);
  rig.AddRefSensor(camera.SensorId());
  reconstruction.AddRig(rig);

  Image image1;
  image1.SetCameraId(camera.camera_id);
  image1.SetImageId(1);
  image1.SetFrameId(1);
  Image image2;
  image2.SetCameraId(camera.camera_id);
  image2.SetImageId(2);
  image2.SetFrameId(1);

  Frame frame;
  frame.SetFrameId(1);
  frame.SetRigId(rig.RigId());
  frame.AddDataId(image1.DataId());
  frame.AddDataId(image2.DataId());
  reconstruction.AddFrame(frame);
  reconstruction.Frame(frame.FrameId()).SetRigFromWorld(Rigid3d());

  reconstruction.RegisterFrame(frame.FrameId());

  // Throws because no image was added.
  EXPECT_ANY_THROW(reconstruction.RegImageIds());
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 2);

  // Throws because second image was not added.
  reconstruction.AddImage(image1);
  EXPECT_ANY_THROW(reconstruction.RegImageIds());
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 2);

  reconstruction.AddImage(image2);
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 2);
  EXPECT_THAT(reconstruction.RegImageIds(), testing::ElementsAre(1, 2));

  // Registering a frame twice is a no-op.
  reconstruction.RegisterFrame(frame.FrameId());
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_EQ(reconstruction.NumRegImages(), 2);
  EXPECT_THAT(reconstruction.RegImageIds(), testing::ElementsAre(1, 2));

  reconstruction.DeRegisterFrame(frame.FrameId());
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumRegImages(), 0);
  EXPECT_THAT(reconstruction.RegImageIds(), testing::IsEmpty());

  // De-registering a frame twice is a no-op.
  reconstruction.DeRegisterFrame(frame.FrameId());
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumRegImages(), 0);
  EXPECT_THAT(reconstruction.RegImageIds(), testing::IsEmpty());
}

TEST(Reconstruction, AddPoint3D) {
  Reconstruction reconstruction;
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  EXPECT_TRUE(reconstruction.ExistsPoint3D(point3D_id));
  EXPECT_EQ(reconstruction.Point3D(point3D_id).track.Length(), 0);
  EXPECT_EQ(reconstruction.Points3D().count(point3D_id), 1);
  EXPECT_EQ(reconstruction.Points3D().size(), 1);
  EXPECT_EQ(reconstruction.NumRigs(), 0);
  EXPECT_EQ(reconstruction.NumCameras(), 0);
  EXPECT_EQ(reconstruction.NumFrames(), 0);
  EXPECT_EQ(reconstruction.NumImages(), 0);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(reconstruction.Point3DIds().count(point3D_id), 1);

  Reconstruction reconstruction2;
  GenerateReconstruction(2, &reconstruction2);
  struct Point3D point3D;
  point3D.xyz = Eigen::Vector3d(1.0, 2.0, 3.0);
  point3D.track.AddElement(1, 0);
  point3D.track.AddElement(2, 1);
  reconstruction2.AddPoint3D(5, point3D);
  EXPECT_EQ(reconstruction2.Point3D(5).track.Length(), 2);
  EXPECT_TRUE(reconstruction2.Image(1).Point2D(0).HasPoint3D());
  EXPECT_TRUE(reconstruction2.Image(2).Point2D(1).HasPoint3D());
  EXPECT_EQ(reconstruction2.NumRigs(), 1);
  EXPECT_EQ(reconstruction2.NumCameras(), 1);
  EXPECT_EQ(reconstruction2.NumFrames(), 2);
  EXPECT_EQ(reconstruction2.NumImages(), 2);
  EXPECT_EQ(reconstruction2.NumRegFrames(), 2);
  EXPECT_EQ(reconstruction2.NumPoints3D(), 1);
  EXPECT_EQ(reconstruction2.Point3DIds().count(5), 1);
}

TEST(Reconstruction, AddObservation) {
  Reconstruction reconstruction;
  GenerateReconstruction(3, &reconstruction);
  Track track;
  track.AddElement(1, 0);
  track.AddElement(2, 1);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), track);
  EXPECT_EQ(reconstruction.Image(1).NumPoints3D(), 1);
  EXPECT_TRUE(reconstruction.Image(1).Point2D(0).HasPoint3D());
  EXPECT_FALSE(reconstruction.Image(1).Point2D(1).HasPoint3D());
  EXPECT_EQ(reconstruction.Image(2).NumPoints3D(), 1);
  EXPECT_FALSE(reconstruction.Image(2).Point2D(0).HasPoint3D());
  EXPECT_TRUE(reconstruction.Image(2).Point2D(1).HasPoint3D());
  EXPECT_EQ(reconstruction.Point3D(point3D_id).track.Length(), 2);
  reconstruction.AddObservation(point3D_id, TrackElement(3, 2));
  EXPECT_EQ(reconstruction.Image(3).NumPoints3D(), 1);
  EXPECT_TRUE(reconstruction.Image(3).Point2D(2).HasPoint3D());
  EXPECT_EQ(reconstruction.Point3D(point3D_id).track.Length(), 3);
}

TEST(Reconstruction, FailedAdditionsPreserveState) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  Track track;
  track.AddElement(2, 0);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(Eigen::Vector3d::Zero(), track);
  track.SetElements({{1, 0}, {2, 0}});
  EXPECT_THROW(reconstruction.AddPoint3D(Eigen::Vector3d::Zero(), track),
               std::invalid_argument);
  EXPECT_THROW(reconstruction.AddPoint3D(kInvalidPoint3DId, Point3D()),
               std::invalid_argument);
  EXPECT_THROW(
      reconstruction.AddObservation(point3D_id + 1, TrackElement(1, 0)),
      std::out_of_range);
  EXPECT_FALSE(reconstruction.Image(1).Point2D(0).HasPoint3D());
  EXPECT_EQ(reconstruction.AddPoint3D(Eigen::Vector3d::Zero(), Track()),
            point3D_id + 1);
  EXPECT_TRUE(reconstruction.IsValid());
}

TEST(Reconstruction, MergePoints3D) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 0), Track());
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id1, TrackElement(2, 0));
  reconstruction.Point3D(point3D_id1).color =
      Eigen::Matrix<uint8_t, 3, 1>(0, 0, 0);
  const point3D_t point3D_id2 =
      reconstruction.AddPoint3D(Eigen::Vector3d(1, 1, 1), Track());
  reconstruction.AddObservation(point3D_id2, TrackElement(1, 1));
  reconstruction.AddObservation(point3D_id2, TrackElement(2, 1));
  reconstruction.Point3D(point3D_id2).color =
      Eigen::Matrix<uint8_t, 3, 1>(20, 20, 20);
  const point3D_t merged_point3D_id =
      reconstruction.MergePoints3D(point3D_id1, point3D_id2);
  EXPECT_FALSE(reconstruction.ExistsPoint3D(point3D_id1));
  EXPECT_FALSE(reconstruction.ExistsPoint3D(point3D_id2));
  EXPECT_TRUE(reconstruction.ExistsPoint3D(merged_point3D_id));
  EXPECT_EQ(reconstruction.Image(1).Point2D(0).point3D_id, merged_point3D_id);
  EXPECT_EQ(reconstruction.Image(1).Point2D(1).point3D_id, merged_point3D_id);
  EXPECT_EQ(reconstruction.Image(2).Point2D(0).point3D_id, merged_point3D_id);
  EXPECT_EQ(reconstruction.Image(2).Point2D(1).point3D_id, merged_point3D_id);
  EXPECT_TRUE(reconstruction.Point3D(merged_point3D_id)
                  .xyz.isApprox(Eigen::Vector3d(0.5, 0.5, 0.5)));
  // Black colors are treated as missing and ignored in the merged color.
  EXPECT_EQ(reconstruction.Point3D(merged_point3D_id).color,
            Eigen::Vector3ub(20, 20, 20));
}

TEST(Reconstruction, MergePoints3DColors) {
  Reconstruction reconstruction;
  GenerateReconstruction(3, &reconstruction);
  const auto merged_color = [&reconstruction](const Eigen::Vector3ub& color1,
                                              const Eigen::Vector3ub& color2) {
    const point3D_t point3D_id1 =
        reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 0), Track());
    reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
    reconstruction.AddObservation(point3D_id1, TrackElement(2, 0));
    reconstruction.Point3D(point3D_id1).color = color1;
    const point3D_t point3D_id2 =
        reconstruction.AddPoint3D(Eigen::Vector3d(1, 1, 1), Track());
    reconstruction.AddObservation(point3D_id2, TrackElement(3, 0));
    reconstruction.Point3D(point3D_id2).color = color2;
    const point3D_t merged_point3D_id =
        reconstruction.MergePoints3D(point3D_id1, point3D_id2);
    const Eigen::Vector3ub color =
        reconstruction.Point3D(merged_point3D_id).color;
    reconstruction.DeletePoint3D(merged_point3D_id);
    return color;
  };

  const Eigen::Vector3ub kBlack(0, 0, 0);
  // Weighted by track length.
  EXPECT_EQ(
      merged_color(Eigen::Vector3ub(30, 60, 90), Eigen::Vector3ub(90, 60, 30)),
      Eigen::Vector3ub(50, 60, 70));
  EXPECT_EQ(merged_color(Eigen::Vector3ub(30, 60, 90), kBlack),
            Eigen::Vector3ub(30, 60, 90));
  EXPECT_EQ(merged_color(kBlack, Eigen::Vector3ub(90, 60, 30)),
            Eigen::Vector3ub(90, 60, 30));
  EXPECT_EQ(merged_color(kBlack, kBlack), kBlack);
}

TEST(Reconstruction, DeletePoint3D) {
  Reconstruction reconstruction;
  GenerateReconstruction(1, &reconstruction);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  reconstruction.AddObservation(point3D_id, TrackElement(1, 0));
  reconstruction.DeletePoint3D(point3D_id);
  EXPECT_FALSE(reconstruction.ExistsPoint3D(point3D_id));
  EXPECT_EQ(reconstruction.Image(1).NumPoints3D(), 0);
}

TEST(Reconstruction, DeleteObservation) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 0), Track());
  reconstruction.AddObservation(point3D_id, TrackElement(1, 0));
  reconstruction.AddObservation(point3D_id, TrackElement(1, 1));
  reconstruction.AddObservation(point3D_id, TrackElement(1, 2));
  reconstruction.DeleteObservation(1, 0);
  EXPECT_EQ(reconstruction.Point3D(point3D_id).track.Length(), 2);
  EXPECT_FALSE(reconstruction.Image(point3D_id).Point2D(0).HasPoint3D());
  reconstruction.DeleteObservation(1, 1);
  EXPECT_FALSE(reconstruction.ExistsPoint3D(point3D_id));
  EXPECT_FALSE(reconstruction.Image(point3D_id).Point2D(1).HasPoint3D());
  EXPECT_FALSE(reconstruction.Image(point3D_id).Point2D(2).HasPoint3D());
}

TEST(Reconstruction, SetRigsAndFrames) {
  Reconstruction reconstruction;
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_rigs = 3;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 8;
  synthetic_dataset_options.num_points3D = 21;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction, database.get());
  for (const auto& [frame_id, _] : reconstruction.Frames()) {
    reconstruction.DeRegisterFrame(frame_id);
  }
  const Reconstruction orig_reconstruction = reconstruction;
  reconstruction.SetRigsAndFrames(database->ReadAllRigs(),
                                  database->ReadAllFrames());
  EXPECT_THAT(reconstruction, ReconstructionEq(orig_reconstruction));
  ExpectEqualSerialization(reconstruction, orig_reconstruction);
}

TEST(Reconstruction, SetRigsAndFramesResetsNumRegImages) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 4;
  synthetic_dataset_options.num_points3D = 0;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  const size_t num_reg_images_before = reconstruction.NumRegImages();
  EXPECT_GT(num_reg_images_before, 0);
  // Copy rigs and frames (with poses) from the reconstruction to re-apply.
  std::vector<class Rig> rigs;
  for (const auto& [_, rig] : reconstruction.Rigs()) {
    rigs.push_back(rig);
  }
  std::vector<class Frame> frames;
  for (auto [_, frame] : reconstruction.Frames()) {
    frame.ResetRigPtr();
    frames.push_back(std::move(frame));
  }
  const size_t num_rigs_before = reconstruction.NumRigs();
  const size_t num_frames_before = reconstruction.NumFrames();
  const size_t num_reg_frames_before = reconstruction.NumRegFrames();
  // Call SetRigsAndFrames while frames are still registered. Previously this
  // would double-count num_reg_images_ because it was not reset to zero.
  reconstruction.SetRigsAndFrames(std::move(rigs), std::move(frames));
  // Verify num_reg_images_ is not double-counted.
  EXPECT_EQ(reconstruction.NumRegImages(), num_reg_images_before);
  // Verify rigs, frames, and registered frames are preserved.
  EXPECT_EQ(reconstruction.NumRigs(), num_rigs_before);
  EXPECT_EQ(reconstruction.NumFrames(), num_frames_before);
  EXPECT_EQ(reconstruction.NumRegFrames(), num_reg_frames_before);
  // Verify every registered frame still has a pose.
  for (const auto& frame_id : reconstruction.RegFrameIds()) {
    EXPECT_TRUE(reconstruction.Frame(frame_id).HasPose());
  }
  // Verify image-to-frame pointers are correctly re-wired.
  for (const auto& [image_id, image] : reconstruction.Images()) {
    EXPECT_TRUE(image.HasFrameId());
    EXPECT_TRUE(image.HasFramePtr());
    EXPECT_EQ(image.FramePtr(), &reconstruction.Frame(image.FrameId()));
  }
}

TEST(Reconstruction, RegisterFrame) {
  Reconstruction reconstruction;
  GenerateReconstruction(1, &reconstruction);
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_TRUE(reconstruction.Image(1).HasPose());
  EXPECT_TRUE(reconstruction.Frame(1).HasPose());
  reconstruction.RegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_TRUE(reconstruction.Image(1).HasPose());
  EXPECT_TRUE(reconstruction.Frame(1).HasPose());
  reconstruction.RegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 1);
  EXPECT_TRUE(reconstruction.Image(1).HasPose());
  EXPECT_TRUE(reconstruction.Frame(1).HasPose());
  reconstruction.DeRegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_FALSE(reconstruction.Image(1).HasPose());
  EXPECT_FALSE(reconstruction.Frame(1).HasPose());
  reconstruction.DeRegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 0);
  EXPECT_FALSE(reconstruction.Image(1).HasPose());
  EXPECT_FALSE(reconstruction.Frame(1).HasPose());
}

TEST(Reconstruction, Normalize) {
  Reconstruction reconstruction;
  GenerateReconstruction(7, &reconstruction);
  for (const auto& [frame_id, _] : reconstruction.Frames()) {
    reconstruction.DeRegisterFrame(frame_id);
  }
  Sim3d tform = reconstruction.Normalize(/*fixed_scale=*/false);
  EXPECT_EQ(tform.scale(), 1);
  EXPECT_EQ(tform.rotation().coeffs(), Eigen::Quaterniond::Identity().coeffs());
  EXPECT_EQ(tform.translation(), Eigen::Vector3d::Zero());
  reconstruction.Frame(1).SetRigFromWorld(Rigid3d());
  reconstruction.Frame(2).SetRigFromWorld(Rigid3d());
  reconstruction.Frame(3).SetRigFromWorld(Rigid3d());
  reconstruction.Frame(1).RigFromWorld().translation().z() = -20.0;
  reconstruction.Frame(2).RigFromWorld().translation().z() = -10.0;
  reconstruction.Frame(3).RigFromWorld().translation().z() = 0.0;
  reconstruction.RegisterFrame(1);
  reconstruction.RegisterFrame(2);
  reconstruction.RegisterFrame(3);
  reconstruction.Normalize(/*fixed_scale=*/true);
  EXPECT_NEAR(
      reconstruction.Image(1).CamFromWorld().translation().z(), -10, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(2).CamFromWorld().translation().z(), 0, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(3).CamFromWorld().translation().z(), 10, 1e-6);
  reconstruction.Normalize(/*fixed_scale=*/false);
  EXPECT_NEAR(
      reconstruction.Image(1).CamFromWorld().translation().z(), -5, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(2).CamFromWorld().translation().z(), 0, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(3).CamFromWorld().translation().z(), 5, 1e-6);
  reconstruction.Normalize(/*fixed_scale=*/false, 5);
  EXPECT_NEAR(
      reconstruction.Image(1).CamFromWorld().translation().z(), -2.5, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(2).CamFromWorld().translation().z(), 0, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(3).CamFromWorld().translation().z(), 2.5, 1e-6);
  reconstruction.Normalize(/*fixed_scale=*/false, 10, 0.0, 1.0);
  EXPECT_NEAR(
      reconstruction.Image(1).CamFromWorld().translation().z(), -5, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(2).CamFromWorld().translation().z(), 0, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(3).CamFromWorld().translation().z(), 5, 1e-6);
  tform = reconstruction.Normalize(/*fixed_scale=*/false, 20);
  EXPECT_NEAR(
      reconstruction.Image(1).CamFromWorld().translation().z(), -10, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(2).CamFromWorld().translation().z(), 0, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(3).CamFromWorld().translation().z(), 10, 1e-6);
  reconstruction.Transform(Inverse(tform));
  EXPECT_NEAR(
      reconstruction.Image(1).CamFromWorld().translation().z(), -5, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(2).CamFromWorld().translation().z(), 0, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(3).CamFromWorld().translation().z(), 5, 1e-6);
  reconstruction.Transform(tform);
  EXPECT_NEAR(
      reconstruction.Image(1).CamFromWorld().translation().z(), -10, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(2).CamFromWorld().translation().z(), 0, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(3).CamFromWorld().translation().z(), 10, 1e-6);
  reconstruction.Image(4).FramePtr()->SetRigFromWorld(Rigid3d());
  reconstruction.Image(5).FramePtr()->SetRigFromWorld(Rigid3d());
  reconstruction.Image(6).FramePtr()->SetRigFromWorld(Rigid3d());
  reconstruction.Image(7).FramePtr()->SetRigFromWorld(Rigid3d());
  reconstruction.Image(4).FramePtr()->RigFromWorld().translation().z() = -7.5;
  reconstruction.Image(5).FramePtr()->RigFromWorld().translation().z() = -5.0;
  reconstruction.Image(6).FramePtr()->RigFromWorld().translation().z() = 5.0;
  reconstruction.Image(7).FramePtr()->RigFromWorld().translation().z() = 7.5;
  reconstruction.RegisterFrame(4);
  reconstruction.RegisterFrame(5);
  reconstruction.RegisterFrame(6);
  reconstruction.RegisterFrame(7);
  reconstruction.Normalize(/*fixed_scale=*/false, 10, 0.0, 1.0);
  EXPECT_NEAR(
      reconstruction.Image(1).CamFromWorld().translation().z(), -5, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(2).CamFromWorld().translation().z(), 0, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(3).CamFromWorld().translation().z(), 5, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(4).CamFromWorld().translation().z(), -3.75, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(5).CamFromWorld().translation().z(), -2.5, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(6).CamFromWorld().translation().z(), 2.5, 1e-6);
  EXPECT_NEAR(
      reconstruction.Image(7).CamFromWorld().translation().z(), 3.75, 1e-6);
}

TEST(Reconstruction, ComputeBoundsAndCentroidEmpty) {
  Reconstruction reconstruction;
  const Eigen::Vector3d centroid = reconstruction.ComputeCentroid(0.0, 1.0);
  const Eigen::AlignedBox3d bbox = reconstruction.ComputeBoundingBox(0.0, 1.0);
  EXPECT_NEAR(centroid(0), 0, 1e-6);
  EXPECT_NEAR(centroid(1), 0, 1e-6);
  EXPECT_NEAR(centroid(2), 0, 1e-6);
  EXPECT_NEAR(bbox.min().x(), 0, 1e-6);
  EXPECT_NEAR(bbox.min().y(), 0, 1e-6);
  EXPECT_NEAR(bbox.min().z(), 0, 1e-6);
  EXPECT_NEAR(bbox.max().x(), 0, 1e-6);
  EXPECT_NEAR(bbox.max().y(), 0, 1e-6);
  EXPECT_NEAR(bbox.max().z(), 0, 1e-6);
}

TEST(Reconstruction, ComputeBoundsAndCentroid) {
  Reconstruction reconstruction;
  reconstruction.AddPoint3D(Eigen::Vector3d(3.0, 0.0, 0.0), Track());
  reconstruction.AddPoint3D(Eigen::Vector3d(0.0, 3.0, 0.0), Track());
  reconstruction.AddPoint3D(Eigen::Vector3d(0.0, 0.0, 3.0), Track());
  const Eigen::Vector3d centroid = reconstruction.ComputeCentroid(0.0, 1.0);
  const Eigen::AlignedBox3d bbox = reconstruction.ComputeBoundingBox(0.0, 1.0);
  EXPECT_NEAR(centroid(0), 1.0, 1e-6);
  EXPECT_NEAR(centroid(1), 1.0, 1e-6);
  EXPECT_NEAR(centroid(2), 1.0, 1e-6);
  EXPECT_NEAR(bbox.min().x(), 0, 1e-6);
  EXPECT_NEAR(bbox.min().y(), 0, 1e-6);
  EXPECT_NEAR(bbox.min().z(), 0, 1e-6);
  EXPECT_NEAR(bbox.max().x(), 3.0, 1e-6);
  EXPECT_NEAR(bbox.max().y(), 3.0, 1e-6);
  EXPECT_NEAR(bbox.max().z(), 3.0, 1e-6);
}

TEST(Reconstruction, Crop) {
  Reconstruction reconstruction;
  GenerateReconstruction(3, &reconstruction);
  point3D_t point_id =
      reconstruction.AddPoint3D(Eigen::Vector3d(0.0, 0.0, 0.0), Track());
  reconstruction.AddObservation(point_id, TrackElement(1, 1));
  point_id = reconstruction.AddPoint3D(Eigen::Vector3d(0.5, 0.5, 0.0), Track());
  reconstruction.AddObservation(point_id, TrackElement(1, 2));
  point_id = reconstruction.AddPoint3D(Eigen::Vector3d(1.0, 1.0, 0.0), Track());
  reconstruction.AddObservation(point_id, TrackElement(2, 3));
  point_id = reconstruction.AddPoint3D(Eigen::Vector3d(0.0, 0.0, 0.5), Track());
  reconstruction.AddObservation(point_id, TrackElement(2, 4));
  point_id = reconstruction.AddPoint3D(Eigen::Vector3d(0.5, 0.5, 1.0), Track());
  reconstruction.AddObservation(point_id, TrackElement(3, 5));

  // Check correct reconstruction setup
  EXPECT_EQ(reconstruction.NumCameras(), 1);
  EXPECT_EQ(reconstruction.NumImages(), 3);
  EXPECT_EQ(reconstruction.NumRegFrames(), 3);
  EXPECT_EQ(reconstruction.NumPoints3D(), 5);

  // Test emtpy reconstruction after cropping.
  const Reconstruction cropped1 = reconstruction.Crop(Eigen::AlignedBox3d(
      Eigen::Vector3d(-1, -1, -1), Eigen::Vector3d(-0.5, -0.5, -0.5)));
  EXPECT_EQ(cropped1.NumCameras(), 1);
  EXPECT_EQ(cropped1.NumImages(), 3);
  EXPECT_EQ(cropped1.NumRegFrames(), 0);
  EXPECT_EQ(cropped1.NumPoints3D(), 0);

  // Test reconstruction with contents after cropping
  const Reconstruction cropped2 = reconstruction.Crop(Eigen::AlignedBox3d(
      Eigen::Vector3d(0.0, 0.0, 0.0), Eigen::Vector3d(0.75, 0.75, 0.75)));
  EXPECT_EQ(cropped2.NumCameras(), 1);
  EXPECT_EQ(cropped2.NumImages(), 3);
  EXPECT_EQ(cropped2.NumRegFrames(), 2);
  EXPECT_EQ(cropped2.NumPoints3D(), 3);
  EXPECT_TRUE(cropped2.Image(1).HasPose());
  EXPECT_TRUE(cropped2.Image(2).HasPose());
  EXPECT_FALSE(cropped2.Image(3).HasPose());
}

TEST(Reconstruction, CropPreservesPointErrors) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);

  Track known_track;
  known_track.AddElement(1, 0);
  const point3D_t known_point3D_id =
      reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 1), known_track);
  reconstruction.Point3D(known_point3D_id).error = 2.5;

  Track unknown_track;
  unknown_track.AddElement(2, 0);
  reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 1), unknown_track);

  const Reconstruction cropped = reconstruction.Crop(Eigen::AlignedBox3d(
      Eigen::Vector3d(-1, -1, -1), Eigen::Vector3d(1, 1, 1)));
  ASSERT_EQ(cropped.NumPoints3D(), 2);
  EXPECT_DOUBLE_EQ(
      cropped.Point3D(cropped.Image(1).Point2D(0).point3D_id).error, 2.5);
  EXPECT_DOUBLE_EQ(
      cropped.Point3D(cropped.Image(2).Point2D(0).point3D_id).error, -1.0);
  EXPECT_DOUBLE_EQ(cropped.ComputeMeanReprojectionError(), 2.5);
}

TEST(Reconstruction, Transform) {
  Reconstruction reconstruction;
  GenerateReconstruction(3, &reconstruction);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(Eigen::Vector3d(1, 1, 1), Track());
  reconstruction.AddObservation(point3D_id, TrackElement(1, 1));
  reconstruction.AddObservation(point3D_id, TrackElement(2, 1));
  reconstruction.Transform(
      Sim3d(2, Eigen::Quaterniond::Identity(), Eigen::Vector3d(0, 1, 2)));
  EXPECT_EQ(reconstruction.Image(1).ProjectionCenter(),
            Eigen::Vector3d(0, 1, 2));
  EXPECT_EQ(reconstruction.Point3D(point3D_id).xyz, Eigen::Vector3d(2, 3, 4));
}

TEST(Reconstruction, FindImageWithName) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  EXPECT_EQ(reconstruction.FindImageWithName("image1"),
            &reconstruction.Image(1));
  EXPECT_EQ(reconstruction.FindImageWithName("image2"),
            &reconstruction.Image(2));
  EXPECT_TRUE(reconstruction.FindImageWithName("image3") == nullptr);
}

TEST(Reconstruction, FindCommonRegImageIds) {
  Reconstruction reconstruction1;
  GenerateReconstruction(5, &reconstruction1);
  Reconstruction reconstruction2;
  GenerateReconstruction(5, &reconstruction2);
  reconstruction1.DeRegisterFrame(1);
  reconstruction1.Image(2).SetName("foo");
  reconstruction2.DeRegisterFrame(3);
  reconstruction2.Image(4).SetName("bar");
  const auto common_image_ids =
      reconstruction1.FindCommonRegImageIds(reconstruction2);
  ASSERT_EQ(common_image_ids.size(), 1);
  EXPECT_EQ(common_image_ids[0].first, 5);
  EXPECT_EQ(common_image_ids[0].second, 5);
  EXPECT_EQ(common_image_ids,
            reconstruction2.FindCommonRegImageIds(reconstruction1));
}

TEST(Reconstruction, ComputeNumObservations) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  EXPECT_EQ(reconstruction.ComputeNumObservations(), 0);
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
  EXPECT_EQ(reconstruction.ComputeNumObservations(), 1);
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 1));
  EXPECT_EQ(reconstruction.ComputeNumObservations(), 2);
  reconstruction.AddObservation(point3D_id1, TrackElement(2, 0));
  EXPECT_EQ(reconstruction.ComputeNumObservations(), 3);
}

TEST(Reconstruction, ComputeMeanTrackLength) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  EXPECT_EQ(reconstruction.ComputeMeanTrackLength(), 0);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  EXPECT_EQ(reconstruction.ComputeMeanTrackLength(), 0);
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
  EXPECT_EQ(reconstruction.ComputeMeanTrackLength(), 1);
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 1));
  EXPECT_EQ(reconstruction.ComputeMeanTrackLength(), 2);
  reconstruction.AddObservation(point3D_id1, TrackElement(2, 0));
  EXPECT_EQ(reconstruction.ComputeMeanTrackLength(), 3);
}

TEST(Reconstruction, ComputeMeanObservationsPerRegImage) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  EXPECT_EQ(reconstruction.ComputeMeanObservationsPerRegImage(), 0);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  EXPECT_EQ(reconstruction.ComputeMeanObservationsPerRegImage(), 0);
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 0));
  EXPECT_EQ(reconstruction.ComputeMeanObservationsPerRegImage(), 0.5);
  reconstruction.AddObservation(point3D_id1, TrackElement(1, 1));
  EXPECT_EQ(reconstruction.ComputeMeanObservationsPerRegImage(), 1.0);
  reconstruction.AddObservation(point3D_id1, TrackElement(2, 0));
  EXPECT_EQ(reconstruction.ComputeMeanObservationsPerRegImage(), 1.5);
}

TEST(Reconstruction, ComputeMeanReprojectionError) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  EXPECT_EQ(reconstruction.ComputeMeanReprojectionError(), 0);
  const point3D_t point3D_id1 =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), Track());
  EXPECT_EQ(reconstruction.ComputeMeanReprojectionError(), 0);
  reconstruction.Point3D(point3D_id1).error = 0.0;
  EXPECT_EQ(reconstruction.ComputeMeanReprojectionError(), 0);
  reconstruction.Point3D(point3D_id1).error = 1.0;
  EXPECT_EQ(reconstruction.ComputeMeanReprojectionError(), 1);
  reconstruction.Point3D(point3D_id1).error = 2.0;
  EXPECT_EQ(reconstruction.ComputeMeanReprojectionError(), 2.0);
}

TEST(Reconstruction, UpdatePoint3DErrors) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  EXPECT_EQ(reconstruction.ComputeMeanReprojectionError(), 0);
  Track track;
  track.AddElement(1, 0);
  reconstruction.Image(1).Point2D(0).xy = Eigen::Vector2d(0.5, 0.5);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 1), track);
  EXPECT_EQ(reconstruction.Point3D(point3D_id).error, -1);
  reconstruction.UpdatePoint3DErrors();
  EXPECT_EQ(reconstruction.Point3D(point3D_id).error, 0);
  reconstruction.Point3D(point3D_id).xyz = Eigen::Vector3d(0, 1, 1);
  reconstruction.UpdatePoint3DErrors();
  EXPECT_EQ(reconstruction.Point3D(point3D_id).error, 1);
}

TEST(Reconstruction, DeleteAllPoints2DAndPoints3D) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 20;
  synthetic_dataset_options.num_points3D = 50;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);
  reconstruction.DeleteAllPoints2DAndPoints3D();
  EXPECT_EQ(reconstruction.NumPoints3D(), 0);
  EXPECT_EQ(reconstruction.ComputeNumObservations(), 0);
  for (const auto& [_, image] : reconstruction.Images()) {
    EXPECT_EQ(image.NumPoints2D(), 0);
    EXPECT_EQ(image.NumPoints3D(), 0);
  }
  EXPECT_TRUE(reconstruction.IsValid());
  ExpectValidPtrs(reconstruction);

  const auto reg_image_ids = reconstruction.RegImageIds();
  Track track;
  for (size_t i = 0; i < 2; ++i) {
    reconstruction.Image(reg_image_ids[i])
        .SetPoints2D(std::vector<Eigen::Vector2d>(1, Eigen::Vector2d::Zero()));
    track.AddElement(reg_image_ids[i], 0);
  }
  reconstruction.AddPoint3D(Eigen::Vector3d(0, 0, 1), track);
  EXPECT_EQ(reconstruction.NumPoints3D(), 1);
  EXPECT_EQ(reconstruction.ComputeNumObservations(), 2);
  EXPECT_TRUE(reconstruction.IsValid());
}

TEST(Reconstruction, TranscribeImageIdsToDatabase) {
  const std::vector<std::string> kImageNames = {
      "test_image1.jpg", "test_image2.jpg", "test_image3.jpg"};

  auto database = Database::Open(kInMemorySqliteDatabasePath);

  Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  database->WriteCamera(camera, /*use_camera_id=*/true);

  // Write images to database.
  Image db_image1;
  db_image1.SetName(kImageNames.at(0));
  db_image1.SetCameraId(camera.camera_id);
  db_image1.SetImageId(database->WriteImage(db_image1));
  Image db_image2;
  db_image2.SetName(kImageNames.at(1));
  db_image2.SetCameraId(camera.camera_id);
  db_image2.SetImageId(database->WriteImage(db_image2));
  Image db_image3;
  db_image3.SetName(kImageNames.at(2));
  db_image3.SetCameraId(camera.camera_id);
  db_image3.SetImageId(database->WriteImage(db_image3));

  // Create a reconstruction with different image IDs but same names.
  Reconstruction reconstruction;
  reconstruction.AddCameraWithTrivialRig(camera);

  const std::vector<image_t> recon_image_ids = {100, 200, 300};
  for (size_t i = 0; i < 3; ++i) {
    Image image;
    image.SetImageId(recon_image_ids.at(i));
    image.SetCameraId(camera.camera_id);
    image.SetName(kImageNames.at(i));
    image.SetPoints2D(
        std::vector<Eigen::Vector2d>(10, Eigen::Vector2d::Zero()));
    reconstruction.AddImageWithTrivialFrame(image, Rigid3d());
  }

  // Add a 3D point with observations to test track updates.
  Track track;
  track.AddElement(recon_image_ids.at(0), 0);
  track.AddElement(recon_image_ids.at(1), 1);
  track.AddElement(recon_image_ids.at(2), 2);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), track);

  reconstruction.TranscribeImageIdsToDatabase(*database);

  // Verify image IDs were updated to match database.
  EXPECT_TRUE(reconstruction.ExistsImage(db_image1.ImageId()));
  EXPECT_TRUE(reconstruction.ExistsImage(db_image2.ImageId()));
  EXPECT_TRUE(reconstruction.ExistsImage(db_image3.ImageId()));
  EXPECT_FALSE(reconstruction.ExistsImage(recon_image_ids.at(0)));
  EXPECT_FALSE(reconstruction.ExistsImage(recon_image_ids.at(1)));
  EXPECT_FALSE(reconstruction.ExistsImage(recon_image_ids.at(2)));

  // Verify image names are preserved.
  EXPECT_EQ(reconstruction.Image(db_image1.ImageId()).Name(),
            kImageNames.at(0));
  EXPECT_EQ(reconstruction.Image(db_image2.ImageId()).Name(),
            kImageNames.at(1));
  EXPECT_EQ(reconstruction.Image(db_image3.ImageId()).Name(),
            kImageNames.at(2));

  // Verify frame IDs and frame data IDs were updated. The database has no
  // frames, so the frame IDs match the image IDs.
  EXPECT_TRUE(
      reconstruction.Frame(db_image1.ImageId()).HasDataId(db_image1.DataId()));
  EXPECT_TRUE(
      reconstruction.Frame(db_image2.ImageId()).HasDataId(db_image2.DataId()));
  EXPECT_TRUE(
      reconstruction.Frame(db_image3.ImageId()).HasDataId(db_image3.DataId()));

  // Verify track elements were updated.
  const Track& updated_track = reconstruction.Point3D(point3D_id).track;
  EXPECT_EQ(updated_track.Length(), 3);
  std::vector<image_t> track_image_ids;
  for (const auto& track_el : updated_track.Elements()) {
    track_image_ids.push_back(track_el.image_id);
  }
  EXPECT_THAT(
      track_image_ids,
      testing::UnorderedElementsAre(
          db_image1.ImageId(), db_image2.ImageId(), db_image3.ImageId()));
}

TEST(Reconstruction, TranscribeImageIdsToDatabaseWithFrames) {
  SyntheticDatasetOptions options;
  options.num_rigs = 2;
  options.num_cameras_per_rig = 2;
  options.num_frames_per_rig = 3;
  Reconstruction orig_reconstruction;
  SynthesizeDataset(options, &orig_reconstruction);
  // The database has no keypoints.
  orig_reconstruction.DeleteAllPoints2DAndPoints3D();

  // Shift the image and frame identifiers in the database by one, such that
  // they partially overlap with the ones in the reconstruction.
  auto database = Database::Open(kInMemorySqliteDatabasePath);
  for (const auto& [_, camera] : orig_reconstruction.Cameras()) {
    database->WriteCamera(camera, /*use_camera_id=*/true);
  }
  for (const auto& [_, rig] : orig_reconstruction.Rigs()) {
    database->WriteRig(rig, /*use_rig_id=*/true);
  }
  for (const auto& [image_id, image] : orig_reconstruction.Images()) {
    Image db_image;
    db_image.SetImageId(image_id + 1);
    db_image.SetName(image.Name());
    db_image.SetCameraId(image.CameraId());
    database->WriteImage(db_image, /*use_image_id=*/true);
  }
  for (const auto& [frame_id, frame] : orig_reconstruction.Frames()) {
    Frame db_frame;
    db_frame.SetFrameId(frame_id + 1);
    db_frame.SetRigId(frame.RigId());
    for (data_t data_id : frame.ImageIds()) {
      ++data_id.id;
      db_frame.AddDataId(data_id);
    }
    database->WriteFrame(db_frame, /*use_frame_id=*/true);
  }

  Reconstruction reconstruction = orig_reconstruction;
  const Frame* frame1 = &reconstruction.Frame(1);
  reconstruction.TranscribeImageIdsToDatabase(*database);
  EXPECT_TRUE(reconstruction.IsValid());
  // References to frames must remain valid.
  EXPECT_EQ(&reconstruction.Frame(2), frame1);
  EXPECT_EQ(reconstruction.NumRegImages(), orig_reconstruction.NumRegImages());
  for (const auto& [image_id, image] : orig_reconstruction.Images()) {
    const Image& new_image = reconstruction.Image(image_id + 1);
    EXPECT_EQ(new_image.Name(), image.Name());
    EXPECT_EQ(new_image.FrameId(), image.FrameId() + 1);
    EXPECT_EQ(new_image.CamFromWorld(), image.CamFromWorld());
  }

  // Loading the database must find all frames instead of adding new ones.
  DatabaseCache::Options cache_options;
  cache_options.load_all_images = true;
  reconstruction.Load(*DatabaseCache::Create(*database, cache_options));
  EXPECT_EQ(reconstruction.NumFrames(), orig_reconstruction.NumFrames());
  EXPECT_EQ(reconstruction.NumImages(), orig_reconstruction.NumImages());

  // Fail if the images of a frame belong to different frames in the database.
  Reconstruction split_reconstruction = orig_reconstruction;
  const std::string name = split_reconstruction.Image(1).Name();
  for (const auto& [image_id, image] : orig_reconstruction.Images()) {
    if (image.FrameId() != orig_reconstruction.Image(1).FrameId()) {
      split_reconstruction.Image(1).SetName(image.Name());
      split_reconstruction.Image(image_id).SetName(name);
      break;
    }
  }
  EXPECT_THAT(
      [&]() { split_reconstruction.TranscribeImageIdsToDatabase(*database); },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("belong to different frames in the database")));

  // Fail if different frames belong to the same frame in the database.
  Reconstruction trivial_reconstruction;
  for (const auto& [_, camera] : orig_reconstruction.Cameras()) {
    trivial_reconstruction.AddCameraWithTrivialRig(camera);
  }
  for (const auto& [image_id, orig_image] : orig_reconstruction.Images()) {
    Image image;
    image.SetImageId(image_id);
    image.SetName(orig_image.Name());
    image.SetCameraId(orig_image.CameraId());
    trivial_reconstruction.AddImageWithTrivialFrame(image, Rigid3d());
  }
  EXPECT_THAT(
      [&]() { trivial_reconstruction.TranscribeImageIdsToDatabase(*database); },
      testing::ThrowsMessage<std::invalid_argument>(
          testing::HasSubstr("Multiple frames belong to frame")));
}

TEST(Reconstruction, TranscribeImageIdsToDatabaseEmptyFrames) {
  const Camera camera =
      Camera::CreateFromModelId(1, CameraModelId::kSimplePinhole, 1, 1, 1);
  Rig rig;
  rig.SetRigId(1);
  rig.AddRefSensor(camera.SensorId());

  for (const bool has_database_frames : {true, false}) {
    // The identifiers of the database frames are 11 and 12, or the image
    // identifiers 1 and 2 for databases without frames.
    const frame_t frame_id_offset = has_database_frames ? 10 : 0;
    auto database = Database::Open(kInMemorySqliteDatabasePath);
    database->WriteCamera(camera, /*use_camera_id=*/true);
    database->WriteRig(rig, /*use_rig_id=*/true);
    for (const image_t image_id : {1, 2}) {
      Image image;
      image.SetImageId(image_id);
      image.SetName(std::to_string(image_id));
      image.SetCameraId(camera.camera_id);
      database->WriteImage(image, /*use_image_id=*/true);
      if (has_database_frames) {
        Frame frame;
        frame.SetFrameId(frame_id_offset + image_id);
        frame.SetRigId(rig.RigId());
        frame.AddDataId(image.DataId());
        database->WriteFrame(frame, /*use_frame_id=*/true);
      }
    }

    // The reconstruction has the first image and two frames without images. The
    // first one uses the identifier of the other frame in the database.
    Reconstruction reconstruction;
    reconstruction.AddCamera(camera);
    reconstruction.AddRig(rig);
    Image image;
    image.SetImageId(5);
    image.SetName("1");
    image.SetCameraId(camera.camera_id);
    reconstruction.AddImageWithTrivialFrame(image, Rigid3d());
    for (const frame_t frame_id : {frame_id_offset + 2, frame_id_offset + 3}) {
      Frame frame;
      frame.SetFrameId(frame_id);
      frame.SetRigId(rig.RigId());
      frame.SetRigFromWorld(Rigid3d());
      reconstruction.AddFrame(frame);
    }

    reconstruction.TranscribeImageIdsToDatabase(*database);
    EXPECT_TRUE(reconstruction.IsValid());
    EXPECT_THAT(
        reconstruction.RegFrameIds(),
        testing::UnorderedElementsAre(
            frame_id_offset + 1, frame_id_offset + 3, frame_id_offset + 4));
    EXPECT_EQ(reconstruction.Image(1).FrameId(), frame_id_offset + 1);
  }
}

TEST(Reconstruction, IsValid) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  Track track;
  track.AddElement(1, 0);
  track.AddElement(2, 1);
  reconstruction.AddPoint3D(RandomEigenVectord<3>(), track);
  EXPECT_TRUE(reconstruction.IsValid());

  // Test empty frame pointer for image.
  {
    Reconstruction reconstruction_copy(reconstruction);
    reconstruction_copy.Image(1).ResetFramePtr();
    EXPECT_FALSE(reconstruction_copy.IsValid());
  }

  // Test breaking track consistency by directly modifying point3D track.
  {
    Reconstruction reconstruction_copy(reconstruction);
    reconstruction_copy.Point3D(1).track.SetElement(0, TrackElement(1, 5));
    EXPECT_FALSE(reconstruction_copy.IsValid());
  }

  // Test registered frame without pose.
  {
    Reconstruction reconstruction_copy(reconstruction);
    reconstruction_copy.Frame(1).ResetPose();
    EXPECT_FALSE(reconstruction_copy.IsValid());
  }
}

TEST(Reconstruction, DeRegisterFrame) {
  Reconstruction reconstruction;
  GenerateReconstruction(3, &reconstruction);
  Track track;
  track.AddElement(1, 0);
  track.AddElement(2, 0);
  const point3D_t point3D_id =
      reconstruction.AddPoint3D(RandomEigenVectord<3>(), track);

  EXPECT_EQ(reconstruction.NumRegFrames(), 3);
  EXPECT_EQ(reconstruction.NumRegImages(), 3);

  reconstruction.DeRegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 2);
  EXPECT_EQ(reconstruction.NumRegImages(), 2);
  EXPECT_TRUE(reconstruction.ExistsFrame(1));
  EXPECT_FALSE(reconstruction.Frame(1).HasPose());
  // The 3D point had observations in images 1 and 2; after de-registering
  // frame 1, the point should be deleted (track becomes too short).
  EXPECT_FALSE(reconstruction.ExistsPoint3D(point3D_id));

  // De-registering an already de-registered frame is a no-op (with warning)
  reconstruction.DeRegisterFrame(1);
  EXPECT_EQ(reconstruction.NumRegFrames(), 2);
}

TEST(Reconstruction, TearDown) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 2;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 10;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // De-register one frame to create an unregistered frame
  const auto reg_frames_before = reconstruction.NumRegFrames();
  const auto frame_ids = reconstruction.RegFrameIds();
  reconstruction.DeRegisterFrame(frame_ids[0]);
  EXPECT_EQ(reconstruction.NumRegFrames(), reg_frames_before - 1);

  // TearDown should remove the unregistered frame and its images
  const auto num_frames_before = reconstruction.NumFrames();
  reconstruction.TearDown();
  EXPECT_LT(reconstruction.NumFrames(), num_frames_before);
  EXPECT_EQ(reconstruction.NumFrames(), reconstruction.NumRegFrames());
  ExpectValidPtrs(reconstruction);
}

TEST(Reconstruction, ConvertToPLY) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  reconstruction.AddPoint3D(
      Eigen::Vector3d(1, 2, 3), Track(), Eigen::Vector3ub(255, 0, 0));
  reconstruction.AddPoint3D(
      Eigen::Vector3d(4, 5, 6), Track(), Eigen::Vector3ub(0, 255, 0));

  const std::vector<PlyPoint> ply_points = reconstruction.ConvertToPLY();
  EXPECT_EQ(ply_points.size(), 2);

  // Decompose into individual EXPECT calls by locating both expected points.
  const auto it_p1 =
      std::find_if(ply_points.begin(), ply_points.end(), [](const PlyPoint& p) {
        return std::abs(p.x - 1.0) < 1e-6;
      });
  const auto it_p2 =
      std::find_if(ply_points.begin(), ply_points.end(), [](const PlyPoint& p) {
        return std::abs(p.x - 4.0) < 1e-6;
      });

  ASSERT_NE(it_p1, ply_points.end());
  ASSERT_NE(it_p2, ply_points.end());

  EXPECT_NEAR(it_p1->y, 2.0, 1e-6);
  EXPECT_NEAR(it_p1->z, 3.0, 1e-6);
  EXPECT_EQ(it_p1->r, 255);
  EXPECT_EQ(it_p1->g, 0);
  EXPECT_EQ(it_p1->b, 0);

  EXPECT_NEAR(it_p2->y, 5.0, 1e-6);
  EXPECT_NEAR(it_p2->z, 6.0, 1e-6);
  EXPECT_EQ(it_p2->r, 0);
  EXPECT_EQ(it_p2->g, 255);
  EXPECT_EQ(it_p2->b, 0);
}

TEST(Reconstruction, ImportPLYFromVector) {
  Reconstruction reconstruction;
  std::vector<PlyPoint> ply_points(2);
  ply_points[0].x = 1;
  ply_points[0].y = 2;
  ply_points[0].z = 3;
  ply_points[0].r = 100;
  ply_points[0].g = 150;
  ply_points[0].b = 200;
  ply_points[1].x = 4;
  ply_points[1].y = 5;
  ply_points[1].z = 6;
  ply_points[1].r = 50;
  ply_points[1].g = 60;
  ply_points[1].b = 70;

  reconstruction.ImportPLY(ply_points);
  EXPECT_EQ(reconstruction.NumPoints3D(), 2);

  // Verify the points were imported correctly by locating both expected points.
  const auto points3D = reconstruction.Points3D();

  const auto it_p1 = std::find_if(
      points3D.begin(), points3D.end(), [](const auto& id_point3D) {
        const auto& point3D = id_point3D.second;
        return std::abs(point3D.xyz(0) - 1.0) < 1e-6;
      });
  const auto it_p2 = std::find_if(
      points3D.begin(), points3D.end(), [](const auto& id_point3D) {
        const auto& point3D = id_point3D.second;
        return std::abs(point3D.xyz(0) - 4.0) < 1e-6;
      });

  ASSERT_NE(it_p1, points3D.end());
  ASSERT_NE(it_p2, points3D.end());

  EXPECT_NEAR(it_p1->second.xyz(1), 2.0, 1e-6);
  EXPECT_NEAR(it_p1->second.xyz(2), 3.0, 1e-6);
  EXPECT_EQ(it_p1->second.color(0), 100);
  EXPECT_EQ(it_p1->second.color(1), 150);
  EXPECT_EQ(it_p1->second.color(2), 200);

  EXPECT_NEAR(it_p2->second.xyz(1), 5.0, 1e-6);
  EXPECT_NEAR(it_p2->second.xyz(2), 6.0, 1e-6);
  EXPECT_EQ(it_p2->second.color(0), 50);
  EXPECT_EQ(it_p2->second.color(1), 60);
  EXPECT_EQ(it_p2->second.color(2), 70);
}

enum class ImportPLYSource { kVector, kBinaryFile, kTextFile };

class ReconstructionImportPLYTest
    : public testing::TestWithParam<ImportPLYSource> {};

TEST_P(ReconstructionImportPLYTest, ReplacesPointsAndClearsObservations) {
  for (const size_t num_ply_points : {0, 2}) {
    Reconstruction reconstruction;
    GenerateReconstruction(2, &reconstruction);
    Track track;
    track.AddElement(1, 0);
    track.AddElement(2, 1);
    const point3D_t old_point3D_id =
        reconstruction.AddPoint3D(Eigen::Vector3d(1, 2, 3), track);
    Track second_track;
    second_track.AddElement(1, 2);
    reconstruction.AddPoint3D(Eigen::Vector3d(2, 3, 4), second_track);
    reconstruction.AddPoint3D(Eigen::Vector3d(3, 4, 5), Track());
    ASSERT_TRUE(reconstruction.IsValid());

    std::vector<PlyPoint> ply_points(num_ply_points);
    for (auto& point : ply_points) {
      point.x = 4;
      point.y = 5;
      point.z = 6;
      point.r = 10;
      point.g = 20;
      point.b = 30;
    }
    if (GetParam() == ImportPLYSource::kVector) {
      reconstruction.ImportPLY(ply_points);
    } else {
      const auto ply_path = CreateTestDir() / "points.ply";
      if (GetParam() == ImportPLYSource::kBinaryFile) {
        WriteBinaryPlyPoints(ply_path, ply_points);
      } else {
        WriteTextPlyPoints(ply_path, ply_points);
      }
      reconstruction.ImportPLY(ply_path);
    }

    EXPECT_TRUE(reconstruction.IsValid());
    EXPECT_FALSE(reconstruction.ExistsPoint3D(old_point3D_id));
    EXPECT_EQ(reconstruction.NumPoints3D(), num_ply_points);
    EXPECT_EQ(reconstruction.NumCameras(), 1);
    EXPECT_EQ(reconstruction.NumRegImages(), 2);
    EXPECT_EQ(reconstruction.NumRegFrames(), 2);
    ExpectValidPtrs(reconstruction);
    for (const auto& [_, image] : reconstruction.Images()) {
      EXPECT_EQ(image.NumPoints2D(), 10);
      EXPECT_EQ(image.NumPoints3D(), 0);
      EXPECT_EQ(image.CamFromWorld().translation(), Eigen::Vector3d::Zero());
      for (const auto& point2D : image.Points2D()) {
        EXPECT_FALSE(point2D.HasPoint3D());
        EXPECT_EQ(point2D.xy, Eigen::Vector2d::Zero());
      }
    }
    for (const auto& [_, point3D] : reconstruction.Points3D()) {
      EXPECT_EQ(point3D.xyz, Eigen::Vector3d(4, 5, 6));
      EXPECT_EQ(point3D.color, Eigen::Vector3ub(10, 20, 30));
      EXPECT_EQ(point3D.track.Length(), 0);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(AllSources,
                         ReconstructionImportPLYTest,
                         testing::Values(ImportPLYSource::kVector,
                                         ImportPLYSource::kBinaryFile,
                                         ImportPLYSource::kTextFile));

TEST(Reconstruction, Point3DIds) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  const point3D_t p1 =
      reconstruction.AddPoint3D(Eigen::Vector3d(1, 2, 3), Track());
  const point3D_t p2 =
      reconstruction.AddPoint3D(Eigen::Vector3d(4, 5, 6), Track());

  auto ids = reconstruction.Point3DIds();
  EXPECT_EQ(ids.size(), 2);
  EXPECT_EQ(ids.count(p1), 1);
  EXPECT_EQ(ids.count(p2), 1);
}

TEST(Reconstruction, ReadWriteTextRoundtrip) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 5;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  reconstruction.WriteText(test_dir);

  Reconstruction loaded;
  loaded.ReadText(test_dir);

  EXPECT_THAT(loaded, ReconstructionEq(reconstruction));
  ExpectValidPtrs(loaded);
}

TEST(Reconstruction, ReadWriteBinaryRoundtrip) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 3;
  synthetic_dataset_options.num_points3D = 5;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  const auto test_dir = CreateTestDir();
  reconstruction.WriteBinary(test_dir);

  Reconstruction loaded;
  loaded.ReadBinary(test_dir);

  EXPECT_THAT(loaded, ReconstructionEq(reconstruction));
  ExpectValidPtrs(loaded);
}

class ReconstructionReadTest : public testing::TestWithParam<bool> {};

TEST_P(ReconstructionReadTest, ReplacesExistingModel) {
  const bool binary = GetParam();
  const auto test_dir = CreateTestDir();
  auto write = [&](const Reconstruction& reconstruction) {
    if (binary) {
      reconstruction.WriteBinary(test_dir);
    } else {
      reconstruction.WriteText(test_dir);
    }
  };
  auto read = [&](Reconstruction& reconstruction) {
    if (binary) {
      reconstruction.ReadBinary(test_dir);
    } else {
      reconstruction.ReadText(test_dir);
    }
  };

  Reconstruction loaded;
  GenerateReconstruction(3, &loaded);
  loaded.AddPoint3D(100, Point3D());

  Reconstruction replacement;
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = 2;
  options.num_frames_per_rig = 2;
  options.num_points3D = 5;
  SynthesizeDataset(options, &replacement);
  replacement.AddPoint3D(7, Point3D());
  write(replacement);
  read(loaded);

  EXPECT_THAT(loaded, ReconstructionEq(replacement));
  EXPECT_EQ(loaded.NumRegFrames(), replacement.NumRegFrames());
  EXPECT_EQ(loaded.NumRegImages(), replacement.NumRegImages());
  EXPECT_THAT(loaded.RegFrameIds(),
              testing::UnorderedElementsAreArray(replacement.RegFrameIds()));
  EXPECT_TRUE(loaded.IsValid());
  EXPECT_EQ(loaded.AddPoint3D(Eigen::Vector3d::Zero(), Track()), 8);
  EXPECT_THAT(loaded.RegImageIds(),
              testing::UnorderedElementsAreArray(replacement.RegImageIds()));

  // An empty model must also replace all state from the previous read.
  write(Reconstruction());
  read(loaded);
  EXPECT_EQ(loaded.NumRegFrames(), 0);
  EXPECT_EQ(loaded.NumRegImages(), 0);
  EXPECT_TRUE(loaded.IsValid());
  EXPECT_EQ(loaded.AddPoint3D(Eigen::Vector3d::Zero(), Track()), 1);
}

INSTANTIATE_TEST_SUITE_P(TextAndBinary,
                         ReconstructionReadTest,
                         testing::Bool());

TEST(Reconstruction, ReadAutoDetectFormat) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions synthetic_dataset_options;
  synthetic_dataset_options.num_rigs = 1;
  synthetic_dataset_options.num_cameras_per_rig = 1;
  synthetic_dataset_options.num_frames_per_rig = 2;
  synthetic_dataset_options.num_points3D = 3;
  SynthesizeDataset(synthetic_dataset_options, &reconstruction);

  // Write binary and verify Read auto-detects binary format
  {
    const auto test_dir = CreateTestDir();
    reconstruction.WriteBinary(test_dir);

    Reconstruction loaded;
    loaded.Read(test_dir);

    EXPECT_THAT(loaded, ReconstructionEq(reconstruction));
    ExpectValidPtrs(loaded);
  }

  // Write text and verify Read auto-detects text format
  {
    const auto test_dir = CreateTestDir();
    reconstruction.WriteText(test_dir);

    Reconstruction loaded;
    loaded.Read(test_dir);

    EXPECT_THAT(loaded, ReconstructionEq(reconstruction));
    ExpectValidPtrs(loaded);
  }
}

TEST(Reconstruction, CreateImageDirs) {
  Reconstruction reconstruction;
  GenerateReconstruction(2, &reconstruction);
  reconstruction.Image(1).SetName("subdir1/image1.jpg");
  reconstruction.Image(2).SetName("subdir2/subdir3/image2.jpg");

  const auto test_dir = CreateTestDir();
  reconstruction.CreateImageDirs(test_dir);

  EXPECT_TRUE(std::filesystem::exists(test_dir / "subdir1"));
  EXPECT_TRUE(std::filesystem::exists(test_dir / "subdir2" / "subdir3"));
}

void WriteSolidColorImages(const Reconstruction& reconstruction,
                           const std::filesystem::path& image_path,
                           const BitmapColor<uint8_t>& color) {
  for (const auto& image_id : reconstruction.RegImageIds()) {
    const auto& image = reconstruction.Image(image_id);
    const auto& camera = reconstruction.Camera(image.CameraId());
    Bitmap bitmap(camera.width, camera.height, /*as_rgb=*/true);
    bitmap.Fill(color);
    bitmap.Write(image_path / image.Name());
  }
}

TEST(Reconstruction, ExtractColorsForAllImages) {
  Reconstruction reconstruction;
  SyntheticDatasetOptions options;
  options.num_rigs = 1;
  options.num_cameras_per_rig = 1;
  options.num_frames_per_rig = 3;
  options.num_points3D = 10;
  options.num_points2D_without_point3D = 2;
  SynthesizeDataset(options, &reconstruction);

  const auto image_path = CreateTestDir() / "images";
  CreateDirIfNotExists(image_path);
  const BitmapColor<uint8_t> kColor(20, 40, 220);
  WriteSolidColorImages(reconstruction, image_path, kColor);

  // Delete one image file so extraction must handle the missing file.
  const auto first_image_id = *reconstruction.RegImageIds().begin();
  const auto& first_image = reconstruction.Image(first_image_id);
  std::filesystem::remove(image_path / first_image.Name());

  reconstruction.ExtractColorsForAllImages(image_path, /*num_threads=*/2);

  for (const auto& point3D_id : reconstruction.Point3DIds()) {
    const auto& color = reconstruction.Point3D(point3D_id).color;
    EXPECT_EQ(color, Eigen::Vector3ub(kColor.r, kColor.g, kColor.b));
  }
}

TEST(Reconstruction, HasMetricScaleLifecycle) {
  Reconstruction reconstruction;
  SynthesizeDataset(SyntheticDatasetOptions(), &reconstruction);
  EXPECT_FALSE(reconstruction.HasMetricScale());

  reconstruction.SetHasMetricScale(true);
  EXPECT_TRUE(reconstruction.HasMetricScale());

  // Copy construction, copy assignment, and Crop preserve metric scale.
  const Reconstruction copy_constructed(reconstruction);
  EXPECT_TRUE(copy_constructed.HasMetricScale());
  Reconstruction copy_assigned;
  copy_assigned = reconstruction;
  EXPECT_TRUE(copy_assigned.HasMetricScale());
  const Reconstruction cropped =
      reconstruction.Crop(reconstruction.ComputeBoundingBox());
  EXPECT_TRUE(cropped.HasMetricScale());

  // Rigid transforms (scale == 1) and Normalize(fixed_scale=true) preserve
  // metric scale.
  reconstruction.Normalize(/*fixed_scale=*/true);
  EXPECT_TRUE(reconstruction.HasMetricScale());
  reconstruction.Transform(
      Sim3d(1.0, Eigen::Quaterniond::Identity(), Eigen::Vector3d(1, 2, 3)));
  EXPECT_TRUE(reconstruction.HasMetricScale());

  // Non-unit scaling and Normalize(fixed_scale=false) clear metric scale.
  reconstruction.Transform(
      Sim3d(2.0, Eigen::Quaterniond::Identity(), Eigen::Vector3d::Zero()));
  EXPECT_FALSE(reconstruction.HasMetricScale());

  reconstruction.SetHasMetricScale(true);
  EXPECT_NE(reconstruction.Normalize(/*fixed_scale=*/false).scale(), 1.0);
  EXPECT_FALSE(reconstruction.HasMetricScale());

  // The flag is not persisted and reading resets it.
  const auto test_dir = CreateTestDir();
  reconstruction.SetHasMetricScale(true);
  reconstruction.WriteBinary(test_dir);
  reconstruction.ReadBinary(test_dir);
  EXPECT_FALSE(reconstruction.HasMetricScale());
}

}  // namespace
}  // namespace colmap
