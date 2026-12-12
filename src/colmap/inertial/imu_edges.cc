// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/inertial/imu_edges.h"

#include "colmap/util/logging.h"
#include "colmap/util/timestamp.h"

#include <algorithm>
#include <utility>

namespace colmap {

std::vector<frame_t> SelectImuStateFrames(const ImuData& imu_data,
                                          const std::vector<frame_t>& frame_ids,
                                          const double state_time_step) {
  THROW_CHECK_GE(state_time_step, 0.0);

  std::vector<std::pair<timestamp_t, frame_t>> timed_frames;
  timed_frames.reserve(frame_ids.size());
  for (const frame_t frame_id : frame_ids) {
    const auto it = imu_data.frame_timestamps.find(frame_id);
    if (it != imu_data.frame_timestamps.end()) {
      timed_frames.emplace_back(it->second, frame_id);
    }
  }
  std::sort(timed_frames.begin(), timed_frames.end());

  // Allow 1% below the step, so that rounded frame timestamps still hit it.
  const timestamp_t min_step = TimestampFromSeconds(0.99 * state_time_step);

  std::vector<frame_t> state_frame_ids;
  state_frame_ids.reserve(timed_frames.size());
  timestamp_t last_timestamp = kInvalidTimestamp;
  for (const auto& [timestamp, frame_id] : timed_frames) {
    if (!state_frame_ids.empty()) {
      const timestamp_t step = timestamp - last_timestamp;
      if (step <= 0 || step < min_step) {
        continue;
      }
    }
    state_frame_ids.push_back(frame_id);
    last_timestamp = timestamp;
  }
  return state_frame_ids;
}

std::vector<ImuEdge> PreintegrateImuEdges(
    const ImuData& imu_data,
    const std::vector<frame_t>& state_frame_ids,
    const ImuPreintegrationOptions& options,
    const Eigen::Vector6d& linearization_biases) {
  std::vector<ImuEdge> edges;
  if (state_frame_ids.size() < 2 || imu_data.measurements.Empty()) {
    return edges;
  }
  edges.reserve(state_frame_ids.size() - 1);

  size_t num_uncovered = 0;
  ImuMeasurements window;
  for (size_t i = 0; i + 1 < state_frame_ids.size(); ++i) {
    const frame_t frame_id1 = state_frame_ids[i];
    const frame_t frame_id2 = state_frame_ids[i + 1];
    const timestamp_t t1 = imu_data.FrameImuTimestamp(frame_id1);
    const timestamp_t t2 = imu_data.FrameImuTimestamp(frame_id2);
    THROW_CHECK_LT(t1, t2) << "State frames must be sorted by time.";

    imu_data.measurements.ExtractMeasurementsInRange(t1, t2, &window);
    if (window.Size() < 2) {
      ++num_uncovered;
      continue;
    }

    ImuEdge& edge = edges.emplace_back();
    edge.frame_id1 = frame_id1;
    edge.frame_id2 = frame_id2;
    edge.integrator =
        std::make_shared<ImuPreintegrator>(options, imu_data.calib, t1, t2);
    edge.integrator->SetLinearizationBiases(linearization_biases);
    edge.integrator->Integrate(window);
    edge.data = edge.integrator->Extract();
  }

  if (num_uncovered > 0) {
    LOG(WARNING) << "No IMU measurements cover " << num_uncovered << " of "
                 << state_frame_ids.size() - 1 << " consecutive frame pairs";
  }
  return edges;
}

}  // namespace colmap
