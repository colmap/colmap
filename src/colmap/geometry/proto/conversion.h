// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/geometry/rigid3.h"

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace colmap {
namespace proto {
class Quaterniond;
class Rigid3d;
class Vector3d;
}  // namespace proto

void ToProto(const Eigen::Vector3d& vec, proto::Vector3d* out);
Eigen::Vector3d FromProto(const proto::Vector3d& msg);

void ToProto(const Eigen::Quaterniond& quat, proto::Quaterniond* out);
Eigen::Quaterniond FromProto(const proto::Quaterniond& msg);

void ToProto(const Rigid3d& rigid, proto::Rigid3d* out);
Rigid3d FromProto(const proto::Rigid3d& msg);

}  // namespace colmap
