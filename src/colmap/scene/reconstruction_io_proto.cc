// SPDX-License-Identifier: BSD-3-Clause

// clang-format off
// Include Protobuf before glog (colmap/util/logging.h): Protobuf >= 36
// transitively includes absl/log/log.h, which redefines glog's LOG_IF.
#include "colmap/scene/proto/reconstruction.pb.h"
#include <google/protobuf/io/coded_stream.h>
#include <google/protobuf/io/zero_copy_stream_impl.h>
#include <google/protobuf/util/delimited_message_util.h>
// clang-format on

#include "colmap/scene/reconstruction_io_proto.h"

#include "colmap/geometry/proto/conversion.h"
#include "colmap/scene/point3d.h"
#include "colmap/scene/proto/conversion.h"
#include "colmap/scene/reconstruction_io_utils.h"
#include "colmap/scene/track.h"
#include "colmap/sensor/proto/conversion.h"
#include "colmap/util/file.h"
#include "colmap/util/logging.h"
#include "colmap/util/types.h"

#include <cstdint>
#include <fstream>
#include <limits>
#include <utility>
#include <vector>

namespace colmap {
namespace {

constexpr uint32_t kProtoFormatVersion = 1;

void Point3DToProto(const point3D_t point3D_id,
                    const Point3D& point3D,
                    proto::Point3D* out) {
  out->Clear();
  out->set_point3d_id(point3D_id);
  ToProto(point3D.xyz, out->mutable_xyz());
  auto* proto_color = out->mutable_color();
  proto_color->set_r(point3D.color(0));
  proto_color->set_g(point3D.color(1));
  proto_color->set_b(point3D.color(2));
  if (point3D.HasError()) {
    out->set_error(point3D.error);
  }
  out->mutable_track()->Reserve(static_cast<int>(point3D.track.Length()));
  for (const TrackElement& track_el : point3D.track.Elements()) {
    auto* proto_el = out->add_track();
    proto_el->set_image_id(track_el.image_id);
    proto_el->set_point2d_idx(track_el.point2D_idx);
  }
}

std::pair<point3D_t, Point3D> Point3DFromProto(const proto::Point3D& msg) {
  THROW_CHECK(msg.has_point3d_id()) << "Point3D proto missing point3d_id";
  THROW_CHECK(msg.has_xyz()) << "Point3D proto missing xyz";

  Point3D point3D;
  point3D.xyz = FromProto(msg.xyz());
  if (msg.has_color()) {
    const auto& color = msg.color();
    THROW_CHECK_LE(color.r(), std::numeric_limits<uint8_t>::max());
    THROW_CHECK_LE(color.g(), std::numeric_limits<uint8_t>::max());
    THROW_CHECK_LE(color.b(), std::numeric_limits<uint8_t>::max());
    point3D.color(0) = static_cast<uint8_t>(color.r());
    point3D.color(1) = static_cast<uint8_t>(color.g());
    point3D.color(2) = static_cast<uint8_t>(color.b());
  }
  if (msg.has_error()) {
    point3D.error = msg.error();
  }

  point3D.track.Reserve(msg.track_size());
  for (const auto& proto_el : msg.track()) {
    THROW_CHECK(proto_el.has_image_id())
        << "TrackElement proto missing image_id";
    THROW_CHECK(proto_el.has_point2d_idx())
        << "TrackElement proto missing point2d_idx";
    point3D.track.AddElement(proto_el.image_id(), proto_el.point2d_idx());
  }
  return {msg.point3d_id(), std::move(point3D)};
}

}  // namespace

bool ExistsReconstructionProto(const std::filesystem::path& path) {
  return ExistsFile(path / kReconstructionMetaProtoFilename) &&
         ExistsFile(path / kImagesProtoFilename) &&
         ExistsFile(path / kPoints3DProtoFilename);
}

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
    reconstruction.AddCamera(FromProto(proto_camera));
  }
  for (const auto& proto_rig : proto_recon.rigs()) {
    reconstruction.AddRig(FromProto(proto_rig));
  }
  for (const auto& proto_frame : proto_recon.frames()) {
    reconstruction.AddFrame(FromProto(proto_frame));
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
    reconstruction.AddImage(FromProto(proto_image, read_point3D_ids));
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
    auto [point3D_id, point3D] = Point3DFromProto(proto_point3D);
    reconstruction.AddPoint3D(point3D_id, std::move(point3D));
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
    ToProto(reconstruction.Camera(camera_id), proto_recon.add_cameras());
  }

  const std::vector<rig_t> rig_ids = ExtractSortedIds(reconstruction.Rigs());
  proto_recon.mutable_rigs()->Reserve(static_cast<int>(rig_ids.size()));
  for (const rig_t rig_id : rig_ids) {
    ToProto(reconstruction.Rig(rig_id), proto_recon.add_rigs());
  }

  const std::vector<frame_t> frame_ids =
      ExtractSortedIds(reconstruction.Frames());
  proto_recon.mutable_frames()->Reserve(static_cast<int>(frame_ids.size()));
  for (const frame_t frame_id : frame_ids) {
    ToProto(reconstruction.Frame(frame_id), proto_recon.add_frames());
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
      ToProto(reconstruction.Image(image_id), &proto_image);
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
      Point3DToProto(
          point3D_id, reconstruction.Point3D(point3D_id), &proto_point3D);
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
