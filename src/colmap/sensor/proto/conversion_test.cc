// SPDX-License-Identifier: BSD-3-Clause

// clang-format off
#include "colmap/sensor/proto/sensor.pb.h"
// clang-format on

#include "colmap/sensor/proto/conversion.h"

#include "colmap/sensor/models.h"

#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>

namespace colmap {
namespace {

TEST(SensorProtoConversion, SensorTypeRoundtripAndInvalid) {
  for (const SensorType type : SensorTypeValues()) {
    if (type == SensorType::INVALID) {
      EXPECT_THROW(ToProto(type), std::invalid_argument);
    } else {
      EXPECT_EQ(FromProto(ToProto(type)), type);
    }
  }
  EXPECT_THROW(FromProto(proto::SENSOR_TYPE_UNSPECIFIED),
               std::invalid_argument);
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  const auto invalid_type = static_cast<proto::SensorType>(9999);
  EXPECT_THROW(FromProto(invalid_type), std::invalid_argument);
}

TEST(SensorProtoConversion, SensorIdAndDataIdRoundtrip) {
  const sensor_t sensor(SensorType::IMU, 7);
  proto::SensorId sensor_msg;
  ToProto(sensor, &sensor_msg);
  EXPECT_EQ(FromProto(sensor_msg), sensor);

  data_t data;
  data.sensor_id = sensor;
  data.id = 1234567890123ULL;
  proto::DataId data_msg;
  ToProto(data, &data_msg);
  EXPECT_EQ(FromProto(data_msg), data);

  EXPECT_THROW(FromProto(proto::SensorId()), std::invalid_argument);
  EXPECT_THROW(FromProto(proto::DataId()), std::invalid_argument);
}

TEST(SensorProtoConversion, AllCameraModelIdsRoundtrip) {
#define CAMERA_MODEL_CASE(CameraModel) \
  EXPECT_EQ(FromProto(ToProto(CameraModel::model_id)), CameraModel::model_id);
  CAMERA_MODEL_CASES
#undef CAMERA_MODEL_CASE

  EXPECT_THROW(ToProto(CameraModelId::kInvalid), std::invalid_argument);
  EXPECT_THROW(FromProto(proto::CAMERA_MODEL_ID_UNSPECIFIED),
               std::invalid_argument);
  // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
  const auto invalid_model = static_cast<proto::CameraModelId>(9999);
  EXPECT_THROW(FromProto(invalid_model), std::invalid_argument);
}

TEST(SensorProtoConversion, RigRoundtripAndErrors) {
  Rig orig;
  orig.SetRigId(3);
  orig.AddRefSensor(sensor_t(SensorType::CAMERA, 1));
  orig.AddSensor(sensor_t(SensorType::CAMERA, 2), std::nullopt);
  orig.AddSensor(sensor_t(SensorType::IMU, 42),
                 Rigid3d(Eigen::Quaterniond(0.5, 0.5, 0.5, 0.5).normalized(),
                         Eigen::Vector3d(0.1, -0.2, 0.3)));

  proto::Rig msg;
  ToProto(orig, &msg);
  EXPECT_EQ(FromProto(msg), orig);

  Rig empty_rig;
  empty_rig.SetRigId(9);
  // Reuse `msg` from above to verify ToProto clears prior sensors/ref_sensor.
  ToProto(empty_rig, &msg);
  EXPECT_EQ(FromProto(msg), empty_rig);

  // Missing rig_id.
  EXPECT_THROW(FromProto(proto::Rig()), std::invalid_argument);

  // Non-ref sensor without ref_sensor_id.
  proto::Rig bad_rig;
  bad_rig.set_rig_id(1);
  ToProto(sensor_t(SensorType::CAMERA, 2),
          bad_rig.add_non_ref_sensors()->mutable_sensor_id());
  EXPECT_THROW(FromProto(bad_rig), std::invalid_argument);
}

}  // namespace
}  // namespace colmap
