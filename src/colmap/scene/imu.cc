// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/imu.h"

namespace colmap {

std::ostream& operator<<(std::ostream& stream, const Imu& imu) {
  stream << "Imu("
         << "imu_id=" << imu.imu_id << ", "
         << "camera_id=" << imu.camera_id << ")";
  return stream;
}

std::ostream& operator<<(std::ostream& stream, const ImuState& state) {
  stream << "ImuState("
         << "vel=[" << state.velocity().transpose() << "], "
         << "bias_gyro=[" << state.bias_gyro().transpose() << "], "
         << "bias_accel=[" << state.bias_accel().transpose() << "])";
  return stream;
}

std::ostream& operator<<(std::ostream& stream, const ImuData& imu_data) {
  stream << "ImuData("
         << "rig_id=" << imu_data.rig_id << ", "
         << "num_measurements=" << imu_data.measurements.Size() << ", "
         << "num_frame_timestamps=" << imu_data.frame_timestamps.size() << ", "
         << "time_offset=" << imu_data.time_offset << ")";
  return stream;
}

}  // namespace colmap
