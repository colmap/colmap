// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/sensor/models/base.h"
#include "colmap/sensor/rig.h"
#include "colmap/util/types.h"

namespace colmap {
namespace proto {
enum CameraModelId : int;
enum SensorType : int;
class DataId;
class Rig;
class SensorId;
}  // namespace proto

proto::SensorType ToProto(SensorType type);
SensorType FromProto(proto::SensorType type);

void ToProto(const sensor_t& sensor_id, proto::SensorId* out);
sensor_t FromProto(const proto::SensorId& msg);

void ToProto(const data_t& data_id, proto::DataId* out);
data_t FromProto(const proto::DataId& msg);

proto::CameraModelId ToProto(CameraModelId model_id);
CameraModelId FromProto(proto::CameraModelId model_id);

void ToProto(const Rig& rig, proto::Rig* out);
Rig FromProto(const proto::Rig& msg);

}  // namespace colmap
