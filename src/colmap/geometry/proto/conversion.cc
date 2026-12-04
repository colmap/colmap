// SPDX-License-Identifier: BSD-3-Clause

// clang-format off
// Include Protobuf before glog (colmap/util/logging.h): Protobuf >= 36
// transitively includes absl/log/log.h, which redefines glog's LOG_IF.
#include "colmap/geometry/proto/geometry.pb.h"
// clang-format on

#include "colmap/geometry/proto/conversion.h"

#include "colmap/util/logging.h"

namespace colmap {

void ToProto(const Eigen::Vector3d& vec, proto::Vector3d* out) {
  out->set_x(vec.x());
  out->set_y(vec.y());
  out->set_z(vec.z());
}

Eigen::Vector3d FromProto(const proto::Vector3d& msg) {
  return Eigen::Vector3d(msg.x(), msg.y(), msg.z());
}

void ToProto(const Eigen::Quaterniond& quat, proto::Quaterniond* out) {
  out->set_w(quat.w());
  out->set_x(quat.x());
  out->set_y(quat.y());
  out->set_z(quat.z());
}

Eigen::Quaterniond FromProto(const proto::Quaterniond& msg) {
  return Eigen::Quaterniond(msg.w(), msg.x(), msg.y(), msg.z());
}

void ToProto(const Rigid3d& rigid, proto::Rigid3d* out) {
  ToProto(rigid.rotation(), out->mutable_rotation());
  ToProto(rigid.translation(), out->mutable_translation());
}

Rigid3d FromProto(const proto::Rigid3d& msg) {
  THROW_CHECK(msg.has_rotation()) << "Rigid3d proto missing rotation";
  THROW_CHECK(msg.has_translation()) << "Rigid3d proto missing translation";
  return Rigid3d(FromProto(msg.rotation()), FromProto(msg.translation()));
}

}  // namespace colmap
