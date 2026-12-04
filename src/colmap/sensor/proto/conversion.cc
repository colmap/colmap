// SPDX-License-Identifier: BSD-3-Clause

// clang-format off
// Include Protobuf before glog (colmap/util/logging.h): Protobuf >= 36
// transitively includes absl/log/log.h, which redefines glog's LOG_IF.
#include "colmap/geometry/proto/geometry.pb.h"
#include "colmap/sensor/proto/sensor.pb.h"
#include "colmap/util/proto/enum.h"
// clang-format on

#include "colmap/sensor/proto/conversion.h"

#include "colmap/geometry/proto/conversion.h"
#include "colmap/sensor/models.h"
#include "colmap/util/logging.h"

#include <optional>
#include <string>
#include <string_view>

namespace colmap {

proto::SensorType ToProto(const SensorType type) {
  return EnumToProto<proto::SensorType>(
      type, "SENSOR_TYPE_", [](const SensorType t) {
        return SensorTypeToString(t);
      });
}

SensorType FromProto(const proto::SensorType type) {
  THROW_CHECK_NE(type, proto::SENSOR_TYPE_UNSPECIFIED)
      << "Invalid proto SensorType: UNSPECIFIED";
  return EnumFromProto<SensorType>(type, "SENSOR_TYPE_", SensorTypeFromString);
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
  return EnumToProto<proto::CameraModelId>(
      model_id, "CAMERA_MODEL_ID_", CameraModelIdToName);
}

CameraModelId FromProto(const proto::CameraModelId model_id) {
  THROW_CHECK_NE(model_id, proto::CAMERA_MODEL_ID_UNSPECIFIED)
      << "Invalid proto CameraModelId: UNSPECIFIED";
  const CameraModelId colmap_id = EnumFromProto<CameraModelId>(
      model_id, "CAMERA_MODEL_ID_", [](const std::string_view name) {
        return CameraModelNameToId(std::string(name));
      });
  THROW_CHECK_NE(colmap_id, CameraModelId::kInvalid)
      << "Unknown proto CameraModelId: " << static_cast<int>(model_id);
  return colmap_id;
}

void ToProto(const Rig& rig, proto::Rig* out) {
  out->Clear();
  out->set_rig_id(rig.RigId());
  if (rig.NumSensors() > 0) {
    ToProto(rig.RefSensorId(), out->mutable_ref_sensor_id());
    out->mutable_non_ref_sensors()->Reserve(
        static_cast<int>(rig.NonRefSensors().size()));
    for (const auto& [sensor_id, sensor_from_rig] : rig.NonRefSensors()) {
      auto* proto_sensor = out->add_non_ref_sensors();
      ToProto(sensor_id, proto_sensor->mutable_sensor_id());
      if (sensor_from_rig.has_value()) {
        ToProto(*sensor_from_rig, proto_sensor->mutable_sensor_from_rig());
      }
    }
  }
}

Rig FromProto(const proto::Rig& msg) {
  THROW_CHECK(msg.has_rig_id()) << "Rig proto missing rig_id";
  Rig rig;
  rig.SetRigId(msg.rig_id());
  if (msg.has_ref_sensor_id()) {
    rig.AddRefSensor(FromProto(msg.ref_sensor_id()));
  } else {
    THROW_CHECK_EQ(msg.non_ref_sensors_size(), 0)
        << "Rig proto has non-ref sensors without ref_sensor_id";
  }
  for (const auto& proto_sensor : msg.non_ref_sensors()) {
    THROW_CHECK(proto_sensor.has_sensor_id())
        << "RigSensor proto missing sensor_id";
    std::optional<Rigid3d> sensor_from_rig;
    if (proto_sensor.has_sensor_from_rig()) {
      sensor_from_rig = FromProto(proto_sensor.sensor_from_rig());
    }
    rig.AddSensor(FromProto(proto_sensor.sensor_id()), sensor_from_rig);
  }
  return rig;
}

}  // namespace colmap
