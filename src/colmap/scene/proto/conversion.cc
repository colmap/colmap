// SPDX-License-Identifier: BSD-3-Clause

// clang-format off
// Include Protobuf before glog (colmap/util/logging.h): Protobuf >= 36
// transitively includes absl/log/log.h, which redefines glog's LOG_IF.
#include "colmap/scene/proto/reconstruction.pb.h"
#include "colmap/util/proto/enum.h"
// clang-format on

#include "colmap/scene/proto/conversion.h"

#include "colmap/geometry/proto/conversion.h"
#include "colmap/scene/point2d.h"
#include "colmap/sensor/proto/conversion.h"
#include "colmap/util/logging.h"

#include <string>
#include <utility>
#include <vector>

namespace colmap {

proto::CameraSource ToProto(const CameraSource source) {
  return EnumToProto<proto::CameraSource>(
      source, "CAMERA_SOURCE_", [](const CameraSource s) {
        return CameraSourceToString(s);
      });
}

CameraSource FromProto(const proto::CameraSource source) {
  return EnumFromProto<CameraSource>(
      source, "CAMERA_SOURCE_", CameraSourceFromString);
}

void ToProto(const Camera& camera, proto::Camera* out) {
  out->Clear();
  out->set_camera_id(camera.camera_id);
  out->set_model_id(ToProto(camera.model_id));
  out->set_width(camera.width);
  out->set_height(camera.height);
  out->mutable_params()->Reserve(static_cast<int>(camera.params.size()));
  for (const double param : camera.params) {
    out->add_params(param);
  }
  out->set_source(ToProto(camera.source));
}

Camera FromProto(const proto::Camera& msg) {
  THROW_CHECK(msg.has_camera_id()) << "Camera proto missing camera_id";
  THROW_CHECK(msg.has_model_id()) << "Camera proto missing model_id";
  Camera camera;
  camera.camera_id = msg.camera_id();
  camera.model_id = FromProto(msg.model_id());
  camera.width = msg.width();
  camera.height = msg.height();
  camera.params.assign(msg.params().begin(), msg.params().end());
  camera.source =
      msg.has_source() ? FromProto(msg.source()) : CameraSource::UNKNOWN;
  THROW_CHECK(camera.VerifyParams());
  return camera;
}

void ToProto(const Frame& frame, proto::Frame* out) {
  out->Clear();
  out->set_frame_id(frame.FrameId());
  out->set_rig_id(frame.RigId());
  if (frame.HasPose()) {
    ToProto(frame.RigFromWorld(), out->mutable_rig_from_world());
  }
  out->mutable_data_ids()->Reserve(static_cast<int>(frame.DataIds().size()));
  for (const data_t& data_id : frame.DataIds()) {
    ToProto(data_id, out->add_data_ids());
  }
}

Frame FromProto(const proto::Frame& msg) {
  THROW_CHECK(msg.has_frame_id()) << "Frame proto missing frame_id";
  THROW_CHECK(msg.has_rig_id()) << "Frame proto missing rig_id";
  Frame frame;
  frame.SetFrameId(msg.frame_id());
  frame.SetRigId(msg.rig_id());
  if (msg.has_rig_from_world()) {
    frame.SetRigFromWorld(FromProto(msg.rig_from_world()));
  }
  for (const auto& proto_data_id : msg.data_ids()) {
    frame.AddDataId(FromProto(proto_data_id));
  }
  return frame;
}

void ToProto(const Image& image, proto::Image* out) {
  out->Clear();
  out->set_image_id(image.ImageId());
  out->set_camera_id(image.CameraId());
  out->set_frame_id(image.FrameId());
  out->set_name(image.Name());
  out->mutable_points2d()->Reserve(static_cast<int>(image.NumPoints2D()));
  for (const struct Point2D& point2D : image.Points2D()) {
    auto* proto_point2D = out->add_points2d();
    proto_point2D->set_x(point2D.xy(0));
    proto_point2D->set_y(point2D.xy(1));
    if (point2D.HasPoint3D()) {
      proto_point2D->set_point3d_id(point2D.point3D_id);
    }
  }
}

Image FromProto(const proto::Image& msg, const bool read_point3D_ids) {
  THROW_CHECK(msg.has_image_id()) << "Image proto missing image_id";
  THROW_CHECK(msg.has_camera_id()) << "Image proto missing camera_id";
  THROW_CHECK(msg.has_frame_id()) << "Image proto missing frame_id";

  class Image image;
  image.SetImageId(msg.image_id());
  image.SetCameraId(msg.camera_id());
  image.SetFrameId(msg.frame_id());
  // Edition 2024 string accessors return absl::string_view.
  image.SetName(std::string(msg.name()));

  std::vector<struct Point2D> points2D;
  points2D.reserve(msg.points2d_size());
  for (const auto& proto_point2D : msg.points2d()) {
    const point3D_t point3D_id =
        (read_point3D_ids && proto_point2D.has_point3d_id())
            ? proto_point2D.point3d_id()
            : kInvalidPoint3DId;
    points2D.push_back(Point2D{
        Eigen::Vector2d(proto_point2D.x(), proto_point2D.y()), point3D_id});
  }
  image.SetPoints2D(std::move(points2D));
  return image;
}

}  // namespace colmap
