// SPDX-License-Identifier: BSD-3-Clause

// clang-format off
#include "colmap/scene/proto/reconstruction.pb.h"
// clang-format on

#include "colmap/scene/proto/conversion.h"

#include "colmap/sensor/models.h"

#include <stdexcept>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(SceneProtoConversion, CameraSourceRoundtripAndInvalid) {
  for (const CameraSource source : CameraSourceValues()) {
    if (source == CameraSource::BEST) {
      EXPECT_THROW(ToProto(source), std::invalid_argument);
    } else {
      EXPECT_EQ(FromProto(ToProto(source)), source);
    }
  }
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  const auto invalid_source = static_cast<proto::CameraSource>(9999);
  EXPECT_THROW(FromProto(invalid_source), std::invalid_argument);
}

TEST(SceneProtoConversion, CameraRoundtripAllModels) {
  camera_t next_id = 1;
  // Reuse one proto::Camera across models to verify ToProto clears prior
  // params.
  proto::Camera msg;
#define CAMERA_MODEL_CASE(CameraModel)                                   \
  {                                                                      \
    const Camera orig = Camera::CreateFromModelId(next_id++,             \
                                                  CameraModel::model_id, \
                                                  500.0,                 \
                                                  640,                   \
                                                  480,                   \
                                                  CameraSource::EXIF);   \
    ASSERT_TRUE(orig.VerifyParams());                                    \
    ToProto(orig, &msg);                                                 \
    EXPECT_EQ(FromProto(msg), orig);                                     \
  }
  CAMERA_MODEL_CASES
#undef CAMERA_MODEL_CASE
}

TEST(SceneProtoConversion, CameraRejectsInvalidMessages) {
  // Missing camera_id / model_id.
  EXPECT_THROW(FromProto(proto::Camera()), std::invalid_argument);

  // Wrong parameter count for PINHOLE.
  proto::Camera bad_params;
  bad_params.set_camera_id(1);
  bad_params.set_model_id(proto::CAMERA_MODEL_ID_PINHOLE);
  bad_params.set_width(640);
  bad_params.set_height(480);
  bad_params.add_params(500.0);
  EXPECT_THROW(FromProto(bad_params), std::invalid_argument);
}

TEST(SceneProtoConversion, FrameRoundtripAndErrors) {
  Frame posed;
  posed.SetFrameId(10);
  posed.SetRigId(2);
  posed.SetRigFromWorld(
      Rigid3d(Eigen::Quaterniond(0.1, -0.2, 0.3, 0.4).normalized(),
              Eigen::Vector3d(1.0, -2.0, 3.0)));
  posed.AddDataId(data_t(sensor_t(SensorType::CAMERA, 1), 100));
  posed.AddDataId(data_t(sensor_t(SensorType::IMU, 5), 200));

  proto::Frame msg;
  ToProto(posed, &msg);
  EXPECT_EQ(FromProto(msg), posed);

  // Reuse `msg` for an unposed frame to verify ToProto clears prior fields.
  Frame unposed;
  unposed.SetFrameId(11);
  unposed.SetRigId(2);
  ToProto(unposed, &msg);
  EXPECT_EQ(FromProto(msg), unposed);

  EXPECT_THROW(FromProto(proto::Frame()), std::invalid_argument);
}

TEST(SceneProtoConversion, ImageRoundtripAndErrors) {
  Image orig;
  orig.SetImageId(7);
  orig.SetCameraId(3);
  orig.SetFrameId(10);
  orig.SetName("dir/img_007.jpg");
  orig.SetPoints2D({Point2D{Eigen::Vector2d(10.5, 20.25), 42},
                    Point2D{Eigen::Vector2d(-1.0, 2.0), kInvalidPoint3DId}});

  proto::Image msg;
  ToProto(orig, &msg);
  EXPECT_EQ(FromProto(msg), orig);

  const Image without_p3d = FromProto(msg, /*read_point3D_ids=*/false);
  EXPECT_EQ(without_p3d.NumPoints2D(), 2);
  EXPECT_FALSE(without_p3d.Point2D(0).HasPoint3D());
  EXPECT_FALSE(without_p3d.Point2D(1).HasPoint3D());

  // Reuse `msg` for an image without keypoints to verify ToProto clears.
  Image empty;
  empty.SetImageId(8);
  empty.SetCameraId(3);
  empty.SetFrameId(11);
  empty.SetName("empty.jpg");
  ToProto(empty, &msg);
  EXPECT_EQ(FromProto(msg), empty);

  EXPECT_THROW(FromProto(proto::Image()), std::invalid_argument);
}

}  // namespace
}  // namespace colmap
