// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/reconstruction_io_proto.h"

#include "colmap/geometry/rigid3.h"
#include "colmap/scene/camera.h"
#include "colmap/scene/frame.h"
#include "colmap/scene/image.h"
#include "colmap/scene/point2d.h"
#include "colmap/scene/point3d.h"
#include "colmap/scene/proto/reconstruction.pb.h"
#include "colmap/scene/reconstruction_io_utils.h"
#include "colmap/scene/track.h"
#include "colmap/sensor/rig.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/types.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <optional>
#include <vector>

#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <google/protobuf/util/delimited_message_util.h>

namespace colmap {
namespace {

constexpr uint32_t kProtoFormatVersion = 1;

void ToProto(const Eigen::Vector3d& vec, proto::Vector3d* out) {
  out->set_x(vec.x());
  out->set_y(vec.y());
  out->set_z(vec.z());
}

Eigen::Vector3d FromProto(const proto::Vector3d& msg) {
  return Eigen::Vector3d(msg.x(), msg.y(), msg.z());
}

void ToProto(const Rigid3d& rigid, proto::Rigid3d* out) {
  auto* rot = out->mutable_rotation();
  rot->set_w(rigid.rotation().w());
  rot->set_x(rigid.rotation().x());
  rot->set_y(rigid.rotation().y());
  rot->set_z(rigid.rotation().z());
  ToProto(rigid.translation(), out->mutable_translation());
}

Rigid3d FromProto(const proto::Rigid3d& msg) {
  THROW_CHECK(msg.has_rotation()) << "Rigid3d proto missing rotation";
  THROW_CHECK(msg.has_translation()) << "Rigid3d proto missing translation";
  const auto& rot = msg.rotation();
  return Rigid3d(Eigen::Quaterniond(rot.w(), rot.x(), rot.y(), rot.z()),
                 FromProto(msg.translation()));
}

proto::SensorType ToProto(const SensorType type) {
  switch (type) {
    case SensorType::CAMERA:
      return proto::SENSOR_TYPE_CAMERA;
    case SensorType::IMU:
      return proto::SENSOR_TYPE_IMU;
    case SensorType::INVALID:
      break;
  }
  LOG(FATAL_THROW) << "Invalid or unknown SensorType: "
                   << static_cast<int>(type);
  return proto::SENSOR_TYPE_UNSPECIFIED;
}

SensorType FromProto(const proto::SensorType type) {
  switch (type) {
    case proto::SENSOR_TYPE_CAMERA:
      return SensorType::CAMERA;
    case proto::SENSOR_TYPE_IMU:
      return SensorType::IMU;
    case proto::SENSOR_TYPE_UNSPECIFIED:
    default:
      LOG(FATAL_THROW) << "Invalid or unknown proto SensorType: "
                       << static_cast<int>(type);
      return SensorType::INVALID;
  }
}

void ToProto(const sensor_t& sensor_id, proto::SensorId* out) {
  out->set_type(ToProto(sensor_id.type));
  out->set_id(sensor_id.id);
}

sensor_t FromProto(const proto::SensorId& msg) {
  THROW_CHECK(msg.has_type()) << "SensorId proto missing type";
  THROW_CHECK(msg.has_id()) << "SensorId proto missing id";
  return sensor_t(FromProto(msg.type()), msg.id());
}

void ToProto(const data_t& data_id, proto::DataId* out) {
  ToProto(data_id.sensor_id, out->mutable_sensor_id());
  out->set_id(data_id.id);
}

data_t FromProto(const proto::DataId& msg) {
  THROW_CHECK(msg.has_sensor_id()) << "DataId proto missing sensor_id";
  THROW_CHECK(msg.has_id()) << "DataId proto missing id";
  data_t data_id;
  data_id.sensor_id = FromProto(msg.sensor_id());
  data_id.id = msg.id();
  return data_id;
}

proto::CameraModelId ToProto(const CameraModelId model_id) {
  switch (model_id) {
    case CameraModelId::kSimplePinhole:
      return proto::CAMERA_MODEL_ID_SIMPLE_PINHOLE;
    case CameraModelId::kPinhole:
      return proto::CAMERA_MODEL_ID_PINHOLE;
    case CameraModelId::kSimpleRadial:
      return proto::CAMERA_MODEL_ID_SIMPLE_RADIAL;
    case CameraModelId::kRadial:
      return proto::CAMERA_MODEL_ID_RADIAL;
    case CameraModelId::kOpenCV:
      return proto::CAMERA_MODEL_ID_OPENCV;
    case CameraModelId::kOpenCVFisheye:
      return proto::CAMERA_MODEL_ID_OPENCV_FISHEYE;
    case CameraModelId::kFullOpenCV:
      return proto::CAMERA_MODEL_ID_FULL_OPENCV;
    case CameraModelId::kFOV:
      return proto::CAMERA_MODEL_ID_FOV;
    case CameraModelId::kSimpleRadialFisheye:
      return proto::CAMERA_MODEL_ID_SIMPLE_RADIAL_FISHEYE;
    case CameraModelId::kRadialFisheye:
      return proto::CAMERA_MODEL_ID_RADIAL_FISHEYE;
    case CameraModelId::kThinPrismFisheye:
      return proto::CAMERA_MODEL_ID_THIN_PRISM_FISHEYE;
    case CameraModelId::kRadTanThinPrismFisheye:
      return proto::CAMERA_MODEL_ID_RAD_TAN_THIN_PRISM_FISHEYE;
    case CameraModelId::kSimpleDivision:
      return proto::CAMERA_MODEL_ID_SIMPLE_DIVISION;
    case CameraModelId::kDivision:
      return proto::CAMERA_MODEL_ID_DIVISION;
    case CameraModelId::kSimpleFisheye:
      return proto::CAMERA_MODEL_ID_SIMPLE_FISHEYE;
    case CameraModelId::kFisheye:
      return proto::CAMERA_MODEL_ID_FISHEYE;
    case CameraModelId::kEUCM:
      return proto::CAMERA_MODEL_ID_EUCM;
    case CameraModelId::kEquirectangular:
      return proto::CAMERA_MODEL_ID_EQUIRECTANGULAR;
    case CameraModelId::kSkewedPinhole:
      return proto::CAMERA_MODEL_ID_SKEWED_PINHOLE;
    case CameraModelId::kInvalid:
      break;
  }
  LOG(FATAL_THROW) << "Invalid or unknown CameraModelId: "
                   << static_cast<int>(model_id);
  return proto::CAMERA_MODEL_ID_UNSPECIFIED;
}

CameraModelId FromProto(const proto::CameraModelId model_id) {
  switch (model_id) {
    case proto::CAMERA_MODEL_ID_SIMPLE_PINHOLE:
      return CameraModelId::kSimplePinhole;
    case proto::CAMERA_MODEL_ID_PINHOLE:
      return CameraModelId::kPinhole;
    case proto::CAMERA_MODEL_ID_SIMPLE_RADIAL:
      return CameraModelId::kSimpleRadial;
    case proto::CAMERA_MODEL_ID_RADIAL:
      return CameraModelId::kRadial;
    case proto::CAMERA_MODEL_ID_OPENCV:
      return CameraModelId::kOpenCV;
    case proto::CAMERA_MODEL_ID_OPENCV_FISHEYE:
      return CameraModelId::kOpenCVFisheye;
    case proto::CAMERA_MODEL_ID_FULL_OPENCV:
      return CameraModelId::kFullOpenCV;
    case proto::CAMERA_MODEL_ID_FOV:
      return CameraModelId::kFOV;
    case proto::CAMERA_MODEL_ID_SIMPLE_RADIAL_FISHEYE:
      return CameraModelId::kSimpleRadialFisheye;
    case proto::CAMERA_MODEL_ID_RADIAL_FISHEYE:
      return CameraModelId::kRadialFisheye;
    case proto::CAMERA_MODEL_ID_THIN_PRISM_FISHEYE:
      return CameraModelId::kThinPrismFisheye;
    case proto::CAMERA_MODEL_ID_RAD_TAN_THIN_PRISM_FISHEYE:
      return CameraModelId::kRadTanThinPrismFisheye;
    case proto::CAMERA_MODEL_ID_SIMPLE_DIVISION:
      return CameraModelId::kSimpleDivision;
    case proto::CAMERA_MODEL_ID_DIVISION:
      return CameraModelId::kDivision;
    case proto::CAMERA_MODEL_ID_SIMPLE_FISHEYE:
      return CameraModelId::kSimpleFisheye;
    case proto::CAMERA_MODEL_ID_FISHEYE:
      return CameraModelId::kFisheye;
    case proto::CAMERA_MODEL_ID_EUCM:
      return CameraModelId::kEUCM;
    case proto::CAMERA_MODEL_ID_EQUIRECTANGULAR:
      return CameraModelId::kEquirectangular;
    case proto::CAMERA_MODEL_ID_SKEWED_PINHOLE:
      return CameraModelId::kSkewedPinhole;
    case proto::CAMERA_MODEL_ID_UNSPECIFIED:
    default:
      LOG(FATAL_THROW) << "Invalid or unknown proto CameraModelId: "
                       << static_cast<int>(model_id);
      return CameraModelId::kInvalid;
  }
}

proto::CameraSource ToProto(const CameraSource source) {
  switch (source) {
    case CameraSource::UNKNOWN:
      return proto::CAMERA_SOURCE_UNKNOWN;
    case CameraSource::USER:
      return proto::CAMERA_SOURCE_USER;
    case CameraSource::GUESS:
      return proto::CAMERA_SOURCE_GUESS;
    case CameraSource::EXIF:
      return proto::CAMERA_SOURCE_EXIF;
    case CameraSource::SINGLE_VIEW:
      return proto::CAMERA_SOURCE_SINGLE_VIEW;
    case CameraSource::VIEW_GRAPH:
      return proto::CAMERA_SOURCE_VIEW_GRAPH;
    case CameraSource::BEST:
      break;
  }
  LOG(FATAL_THROW) << "Invalid or unknown CameraSource: "
                   << static_cast<int>(source);
  return proto::CAMERA_SOURCE_UNKNOWN;
}

CameraSource FromProto(const proto::CameraSource source) {
  switch (source) {
    case proto::CAMERA_SOURCE_UNKNOWN:
      return CameraSource::UNKNOWN;
    case proto::CAMERA_SOURCE_USER:
      return CameraSource::USER;
    case proto::CAMERA_SOURCE_GUESS:
      return CameraSource::GUESS;
    case proto::CAMERA_SOURCE_EXIF:
      return CameraSource::EXIF;
    case proto::CAMERA_SOURCE_SINGLE_VIEW:
      return CameraSource::SINGLE_VIEW;
    case proto::CAMERA_SOURCE_VIEW_GRAPH:
      return CameraSource::VIEW_GRAPH;
    default:
      LOG(FATAL_THROW) << "Unknown proto CameraSource: "
                       << static_cast<int>(source);
      return CameraSource::UNKNOWN;
  }
}

}  // namespace

void ReadReconstructionMetaProto(Reconstruction& reconstruction,
                                 std::istream& stream) {
  THROW_CHECK(stream.good());

  proto::Reconstruction proto_recon;
  THROW_CHECK(proto_recon.ParseFromIstream(&stream))
      << "Failed to parse reconstruction protobuf";
  THROW_CHECK_EQ(proto_recon.format_version(), kProtoFormatVersion)
      << "Unsupported reconstruction protobuf format version: "
      << proto_recon.format_version();

  for (const auto& proto_camera : proto_recon.cameras()) {
    THROW_CHECK(proto_camera.has_camera_id())
        << "Camera proto missing camera_id";
    THROW_CHECK(proto_camera.has_model_id()) << "Camera proto missing model_id";
    struct Camera camera;
    camera.camera_id = proto_camera.camera_id();
    camera.model_id = FromProto(proto_camera.model_id());
    camera.width = proto_camera.width();
    camera.height = proto_camera.height();
    camera.params.assign(proto_camera.params().begin(),
                         proto_camera.params().end());
    camera.source = proto_camera.has_source() ? FromProto(proto_camera.source())
                                              : CameraSource::UNKNOWN;
    THROW_CHECK(camera.VerifyParams());
    reconstruction.AddCamera(std::move(camera));
  }

  for (const auto& proto_rig : proto_recon.rigs()) {
    THROW_CHECK(proto_rig.has_rig_id()) << "Rig proto missing rig_id";
    Rig rig;
    rig.SetRigId(proto_rig.rig_id());
    if (proto_rig.has_ref_sensor_id()) {
      rig.AddRefSensor(FromProto(proto_rig.ref_sensor_id()));
    } else {
      THROW_CHECK_EQ(proto_rig.non_ref_sensors_size(), 0)
          << "Rig proto has non-ref sensors without ref_sensor_id";
    }
    for (const auto& proto_sensor : proto_rig.non_ref_sensors()) {
      THROW_CHECK(proto_sensor.has_sensor_id())
          << "RigSensor proto missing sensor_id";
      std::optional<Rigid3d> sensor_from_rig;
      if (proto_sensor.has_sensor_from_rig()) {
        sensor_from_rig = FromProto(proto_sensor.sensor_from_rig());
      }
      rig.AddSensor(FromProto(proto_sensor.sensor_id()), sensor_from_rig);
    }
    reconstruction.AddRig(std::move(rig));
  }

  for (const auto& proto_frame : proto_recon.frames()) {
    THROW_CHECK(proto_frame.has_frame_id()) << "Frame proto missing frame_id";
    THROW_CHECK(proto_frame.has_rig_id()) << "Frame proto missing rig_id";
    Frame frame;
    frame.SetFrameId(proto_frame.frame_id());
    frame.SetRigId(proto_frame.rig_id());
    if (proto_frame.has_rig_from_world()) {
      frame.SetRigFromWorld(FromProto(proto_frame.rig_from_world()));
    }
    for (const auto& proto_data_id : proto_frame.data_ids()) {
      frame.AddDataId(FromProto(proto_data_id));
    }
    reconstruction.AddFrame(std::move(frame));
  }
}

void ReadReconstructionMetaProto(Reconstruction& reconstruction,
                                 const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);
  ReadReconstructionMetaProto(reconstruction, file);
}

void ReadImagesProto(Reconstruction& reconstruction,
                     std::istream& stream,
                     const bool read_point3D_ids) {
  THROW_CHECK(stream.good());

  google::protobuf::io::IstreamInputStream raw_input(&stream);
  proto::Image proto_image;
  bool clean_eof = false;
  for (;;) {
    proto_image.Clear();
    if (!google::protobuf::util::ParseDelimitedFromZeroCopyStream(
            &proto_image, &raw_input, &clean_eof)) {
      break;
    }
    THROW_CHECK(proto_image.has_image_id()) << "Image proto missing image_id";
    THROW_CHECK(proto_image.has_camera_id()) << "Image proto missing camera_id";
    THROW_CHECK(proto_image.has_frame_id()) << "Image proto missing frame_id";

    class Image image;
    image.SetImageId(proto_image.image_id());
    image.SetCameraId(proto_image.camera_id());
    image.SetFrameId(proto_image.frame_id());
    // Edition 2024 string accessors return absl::string_view.
    image.SetName(std::string(proto_image.name()));

    std::vector<struct Point2D> points2D;
    points2D.reserve(proto_image.points2d_size());
    for (const auto& proto_point2D : proto_image.points2d()) {
      const point3D_t point3D_id =
          (read_point3D_ids && proto_point2D.has_point3d_id())
              ? proto_point2D.point3d_id()
              : kInvalidPoint3DId;
      points2D.push_back(Point2D{
          Eigen::Vector2d(proto_point2D.x(), proto_point2D.y()), point3D_id});
    }
    image.SetPoints2D(std::move(points2D));
    reconstruction.AddImage(std::move(image));
  }
  THROW_CHECK(clean_eof) << "Failed to parse delimited images protobuf stream";
  THROW_CHECK(!stream.bad()) << "I/O error while reading images protobuf";
}

void ReadImagesProto(Reconstruction& reconstruction,
                     const std::filesystem::path& path,
                     const bool read_point3D_ids) {
  std::ifstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);
  ReadImagesProto(reconstruction, file, read_point3D_ids);
}

void ReadPoints3DProto(Reconstruction& reconstruction, std::istream& stream) {
  THROW_CHECK(stream.good());

  google::protobuf::io::IstreamInputStream raw_input(&stream);
  proto::Point3D proto_point3D;
  bool clean_eof = false;
  for (;;) {
    proto_point3D.Clear();
    if (!google::protobuf::util::ParseDelimitedFromZeroCopyStream(
            &proto_point3D, &raw_input, &clean_eof)) {
      break;
    }
    THROW_CHECK(proto_point3D.has_point3d_id())
        << "Point3D proto missing point3d_id";
    THROW_CHECK(proto_point3D.has_xyz()) << "Point3D proto missing xyz";

    struct Point3D point3D;
    point3D.xyz = FromProto(proto_point3D.xyz());
    if (proto_point3D.has_color()) {
      const auto& color = proto_point3D.color();
      THROW_CHECK_LE(color.r(), std::numeric_limits<uint8_t>::max());
      THROW_CHECK_LE(color.g(), std::numeric_limits<uint8_t>::max());
      THROW_CHECK_LE(color.b(), std::numeric_limits<uint8_t>::max());
      point3D.color(0) = static_cast<uint8_t>(color.r());
      point3D.color(1) = static_cast<uint8_t>(color.g());
      point3D.color(2) = static_cast<uint8_t>(color.b());
    }
    if (proto_point3D.has_error()) {
      point3D.error = proto_point3D.error();
    }

    point3D.track.Reserve(proto_point3D.track_size());
    for (const auto& proto_el : proto_point3D.track()) {
      THROW_CHECK(proto_el.has_image_id())
          << "TrackElement proto missing image_id";
      THROW_CHECK(proto_el.has_point2d_idx())
          << "TrackElement proto missing point2d_idx";
      point3D.track.AddElement(proto_el.image_id(), proto_el.point2d_idx());
    }

    reconstruction.AddPoint3D(proto_point3D.point3d_id(), std::move(point3D));
  }
  THROW_CHECK(clean_eof)
      << "Failed to parse delimited points3D protobuf stream";
  THROW_CHECK(!stream.bad()) << "I/O error while reading points3D protobuf";
}

void ReadPoints3DProto(Reconstruction& reconstruction,
                       const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  THROW_CHECK_FILE_OPEN(file, path);
  ReadPoints3DProto(reconstruction, file);
}

void WriteReconstructionMetaProto(const Reconstruction& reconstruction,
                                  std::ostream& stream) {
  THROW_CHECK(stream.good());

  proto::Reconstruction proto_recon;
  proto_recon.set_format_version(kProtoFormatVersion);

  const std::vector<camera_t> camera_ids =
      ExtractSortedIds(reconstruction.Cameras());
  proto_recon.mutable_cameras()->Reserve(static_cast<int>(camera_ids.size()));
  for (const camera_t camera_id : camera_ids) {
    const struct Camera& camera = reconstruction.Camera(camera_id);
    auto* proto_camera = proto_recon.add_cameras();
    proto_camera->set_camera_id(camera.camera_id);
    proto_camera->set_model_id(ToProto(camera.model_id));
    proto_camera->set_width(camera.width);
    proto_camera->set_height(camera.height);
    proto_camera->mutable_params()->Reserve(
        static_cast<int>(camera.params.size()));
    for (const double param : camera.params) {
      proto_camera->add_params(param);
    }
    proto_camera->set_source(ToProto(camera.source));
  }

  const std::vector<rig_t> rig_ids = ExtractSortedIds(reconstruction.Rigs());
  proto_recon.mutable_rigs()->Reserve(static_cast<int>(rig_ids.size()));
  for (const rig_t rig_id : rig_ids) {
    const class Rig& rig = reconstruction.Rig(rig_id);
    auto* proto_rig = proto_recon.add_rigs();
    proto_rig->set_rig_id(rig.RigId());
    if (rig.NumSensors() > 0) {
      ToProto(rig.RefSensorId(), proto_rig->mutable_ref_sensor_id());
      proto_rig->mutable_non_ref_sensors()->Reserve(
          static_cast<int>(rig.NonRefSensors().size()));
      for (const auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
        auto* proto_sensor = proto_rig->add_non_ref_sensors();
        ToProto(sensor_id, proto_sensor->mutable_sensor_id());
        if (sensor_from_rig.has_value()) {
          ToProto(*sensor_from_rig, proto_sensor->mutable_sensor_from_rig());
        }
      }
    }
  }

  const std::vector<frame_t> frame_ids =
      ExtractSortedIds(reconstruction.Frames());
  proto_recon.mutable_frames()->Reserve(static_cast<int>(frame_ids.size()));
  for (const frame_t frame_id : frame_ids) {
    const class Frame& frame = reconstruction.Frame(frame_id);
    auto* proto_frame = proto_recon.add_frames();
    proto_frame->set_frame_id(frame.FrameId());
    proto_frame->set_rig_id(frame.RigId());
    if (frame.HasPose()) {
      ToProto(frame.RigFromWorld(), proto_frame->mutable_rig_from_world());
    }
    proto_frame->mutable_data_ids()->Reserve(
        static_cast<int>(frame.DataIds().size()));
    for (const data_t& data_id : frame.DataIds()) {
      ToProto(data_id, proto_frame->add_data_ids());
    }
  }

  THROW_CHECK(proto_recon.SerializeToOstream(&stream))
      << "Failed to serialize reconstruction protobuf";
  THROW_CHECK(stream.good());
}

void WriteReconstructionMetaProto(const Reconstruction& reconstruction,
                                  const std::filesystem::path& path) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  THROW_CHECK_FILE_OPEN(file, path);
  WriteReconstructionMetaProto(reconstruction, file);
}

void WriteImagesProto(const Reconstruction& reconstruction,
                      std::ostream& stream) {
  THROW_CHECK(stream.good());

  const std::vector<image_t> image_ids =
      ExtractSortedIds(reconstruction.Images());
  proto::Image proto_image;
  {
    google::protobuf::io::OstreamOutputStream raw_output(&stream);
    google::protobuf::io::CodedOutputStream coded_output(&raw_output);
    for (const image_t image_id : image_ids) {
      const class Image& image = reconstruction.Image(image_id);
      proto_image.Clear();
      proto_image.set_image_id(image.ImageId());
      proto_image.set_camera_id(image.CameraId());
      proto_image.set_frame_id(image.FrameId());
      proto_image.set_name(image.Name());
      proto_image.mutable_points2d()->Reserve(
          static_cast<int>(image.NumPoints2D()));
      for (const struct Point2D& point2D : image.Points2D()) {
        auto* proto_point2D = proto_image.add_points2d();
        proto_point2D->set_x(point2D.xy(0));
        proto_point2D->set_y(point2D.xy(1));
        if (point2D.HasPoint3D()) {
          proto_point2D->set_point3d_id(point2D.point3D_id);
        }
      }
      THROW_CHECK(google::protobuf::util::SerializeDelimitedToCodedStream(
          proto_image, &coded_output))
          << "Failed to serialize image " << image_id << " to protobuf stream";
    }
    THROW_CHECK(!coded_output.HadError())
        << "Error writing delimited images protobuf stream";
  }
  THROW_CHECK(stream.good());
}

void WriteImagesProto(const Reconstruction& reconstruction,
                      const std::filesystem::path& path) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  THROW_CHECK_FILE_OPEN(file, path);
  WriteImagesProto(reconstruction, file);
}

void WritePoints3DProto(const Reconstruction& reconstruction,
                        std::ostream& stream) {
  THROW_CHECK(stream.good());

  const std::vector<point3D_t> point3D_ids =
      ExtractSortedIds(reconstruction.Points3D());
  proto::Point3D proto_point3D;
  {
    google::protobuf::io::OstreamOutputStream raw_output(&stream);
    google::protobuf::io::CodedOutputStream coded_output(&raw_output);
    for (const point3D_t point3D_id : point3D_ids) {
      const struct Point3D& point3D = reconstruction.Point3D(point3D_id);
      proto_point3D.Clear();
      proto_point3D.set_point3d_id(point3D_id);
      ToProto(point3D.xyz, proto_point3D.mutable_xyz());
      auto* proto_color = proto_point3D.mutable_color();
      proto_color->set_r(point3D.color(0));
      proto_color->set_g(point3D.color(1));
      proto_color->set_b(point3D.color(2));
      if (point3D.HasError()) {
        proto_point3D.set_error(point3D.error);
      }
      proto_point3D.mutable_track()->Reserve(
          static_cast<int>(point3D.track.Length()));
      for (const TrackElement& track_el : point3D.track.Elements()) {
        auto* proto_el = proto_point3D.add_track();
        proto_el->set_image_id(track_el.image_id);
        proto_el->set_point2d_idx(track_el.point2D_idx);
      }
      THROW_CHECK(google::protobuf::util::SerializeDelimitedToCodedStream(
          proto_point3D, &coded_output))
          << "Failed to serialize point3D " << point3D_id
          << " to protobuf stream";
    }
    THROW_CHECK(!coded_output.HadError())
        << "Error writing delimited points3D protobuf stream";
  }
  THROW_CHECK(stream.good());
}

void WritePoints3DProto(const Reconstruction& reconstruction,
                        const std::filesystem::path& path) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  THROW_CHECK_FILE_OPEN(file, path);
  WritePoints3DProto(reconstruction, file);
}

}  // namespace colmap
