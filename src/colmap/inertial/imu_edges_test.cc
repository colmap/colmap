// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/inertial/imu_edges.h"

#include "colmap/util/timestamp.h"

#include <cmath>
#include <functional>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <gtest/gtest.h>

namespace colmap {
namespace {

// IMU samples at `rate` Hz over [0, duration] seconds on the IMU clock, with
// the angular rate given as a function of time.
ImuMeasurements MakeMeasurements(
    double duration,
    double rate,
    const std::function<Eigen::Vector3d(double)>& gyro_at) {
  std::vector<ImuMeasurement> ms;
  const int num_samples = static_cast<int>(std::round(duration * rate));
  for (int i = 0; i <= num_samples; ++i) {
    const double t = i / rate;
    ms.emplace_back(
        TimestampFromSeconds(t), gyro_at(t), Eigen::Vector3d::Zero());
  }
  return ImuMeasurements(std::move(ms));
}

// Frames 1..num_frames on the camera clock, `period` nanoseconds apart and
// starting at `t0` seconds.
void AddFrameTimestamps(ImuData* imu_data,
                        int num_frames,
                        timestamp_t period,
                        double t0 = 0.0) {
  for (int i = 0; i < num_frames; ++i) {
    imu_data->frame_timestamps.emplace(static_cast<frame_t>(i + 1),
                                       TimestampFromSeconds(t0) + i * period);
  }
}

// A 30 Hz camera whose frame period is rounded to the nanosecond.
constexpr timestamp_t k30HzPeriod = 33333333;

std::vector<frame_t> AllFrames(const ImuData& imu_data) {
  std::vector<frame_t> frame_ids;
  for (const auto& [frame_id, _] : imu_data.frame_timestamps) {
    frame_ids.push_back(frame_id);
  }
  return frame_ids;
}

TEST(ImuData, FrameImuTimestampAddsTimeOffset) {
  ImuData imu_data;
  imu_data.frame_timestamps.emplace(7, 1000000000);
  imu_data.time_offset = 0.25;  // t_imu = t_cam + time_offset
  EXPECT_TRUE(imu_data.HasFrameTimestamp(7));
  EXPECT_FALSE(imu_data.HasFrameTimestamp(8));
  EXPECT_EQ(imu_data.FrameImuTimestamp(7), 1250000000);
  imu_data.time_offset = -0.25;
  EXPECT_EQ(imu_data.FrameImuTimestamp(7), 750000000);
}

TEST(SelectImuStateFrames, EveryFrame) {
  ImuData imu_data;
  AddFrameTimestamps(&imu_data, 30, k30HzPeriod);
  // Frame 100 has no timestamp and is ignored.
  std::vector<frame_t> frame_ids = AllFrames(imu_data);
  frame_ids.push_back(100);
  const std::vector<frame_t> state_frame_ids =
      SelectImuStateFrames(imu_data, frame_ids, /*state_time_step=*/0.0);
  ASSERT_EQ(state_frame_ids.size(), 30);
  for (int i = 0; i < 30; ++i) {
    EXPECT_EQ(state_frame_ids[i], i + 1);  // sorted by time
  }
}

TEST(SelectImuStateFrames, TimeStep) {
  ImuData imu_data;
  // 6 frames span 0.2 s minus 2 ns, which must still count as 0.2 s.
  AddFrameTimestamps(&imu_data, 61, k30HzPeriod);
  const std::vector<frame_t> state_frame_ids = SelectImuStateFrames(
      imu_data, AllFrames(imu_data), /*state_time_step=*/0.2);
  ASSERT_EQ(state_frame_ids.size(), 11);
  for (int i = 0; i < 11; ++i) {
    EXPECT_EQ(state_frame_ids[i], 6 * i + 1);
  }
}

TEST(SelectImuStateFrames, SkipsDuplicateTimestamps) {
  ImuData imu_data;
  imu_data.frame_timestamps.emplace(1, 0);
  imu_data.frame_timestamps.emplace(2, 0);
  imu_data.frame_timestamps.emplace(3, 1000);
  const std::vector<frame_t> state_frame_ids =
      SelectImuStateFrames(imu_data, {1, 2, 3}, /*state_time_step=*/0.0);
  ASSERT_EQ(state_frame_ids.size(), 2);
  EXPECT_EQ(imu_data.frame_timestamps.at(state_frame_ids[0]), 0);
  EXPECT_EQ(state_frame_ids[1], 3);
}

TEST(PreintegrateImuEdges, ConstantRotationRate) {
  Eigen::Vector3d gyro(0.3, -0.2, 0.5);
  ImuData imu_data;
  imu_data.measurements = MakeMeasurements(
      /*duration=*/2.0, /*rate=*/200.0, [&](double) { return gyro; });
  // Camera frames do not fall on IMU samples, so the edges start and end
  // between samples.
  AddFrameTimestamps(&imu_data, 40, k30HzPeriod, /*t0=*/0.1013);
  const std::vector<frame_t> state_frame_ids = SelectImuStateFrames(
      imu_data, AllFrames(imu_data), /*state_time_step=*/0.1);
  ASSERT_EQ(state_frame_ids.size(), 14);

  const std::vector<ImuEdge> edges = PreintegrateImuEdges(
      imu_data, state_frame_ids, ImuPreintegrationOptions());
  ASSERT_EQ(edges.size(), state_frame_ids.size() - 1);
  for (size_t i = 0; i < edges.size(); ++i) {
    const ImuEdge& edge = edges[i];
    EXPECT_EQ(edge.frame_id1, state_frame_ids[i]);
    EXPECT_EQ(edge.frame_id2, state_frame_ids[i + 1]);
    ASSERT_NE(edge.integrator, nullptr);
    const double dt =
        TimestampDiffSeconds(imu_data.frame_timestamps.at(edge.frame_id2),
                             imu_data.frame_timestamps.at(edge.frame_id1));
    EXPECT_NEAR(edge.data.delta_t, dt, 1e-9);
    // delta_R = body_from_world_j * world_from_body_i = Exp(-gyro * dt).
    const Eigen::Quaterniond expected(
        Eigen::AngleAxisd(gyro.norm() * dt, -gyro.normalized()));
    EXPECT_NEAR(edge.data.delta_R.angularDistance(expected), 0.0, 1e-9);
  }
}

TEST(PreintegrateImuEdges, TimeOffsetSign) {
  // The IMU turns at 1 rad/s about z from 1 s on its own clock, and is still
  // before. The two frames are at 0.5 s and 0.7 s on the camera clock. With
  // t_imu = t_cam + 0.5 s, their window [1.0, 1.2] s lies fully in the turn.
  const double t_on = 1.0;
  ImuData imu_data;
  imu_data.measurements =
      MakeMeasurements(/*duration=*/2.0, /*rate=*/1000.0, [&](double t) {
        return t < t_on ? Eigen::Vector3d::Zero() : Eigen::Vector3d(0, 0, 1);
      });
  imu_data.frame_timestamps.emplace(1, TimestampFromSeconds(0.5));
  imu_data.frame_timestamps.emplace(2, TimestampFromSeconds(0.7));

  imu_data.time_offset = 0.5;
  std::vector<ImuEdge> edges =
      PreintegrateImuEdges(imu_data, {1, 2}, ImuPreintegrationOptions());
  ASSERT_EQ(edges.size(), 1);
  EXPECT_NEAR(
      edges[0].data.delta_R.angularDistance(Eigen::Quaterniond::Identity()),
      0.2,
      1e-6);

  // With the opposite sign, the window [0.0, 0.2] s sees no rotation.
  imu_data.time_offset = -0.5;
  edges = PreintegrateImuEdges(imu_data, {1, 2}, ImuPreintegrationOptions());
  ASSERT_EQ(edges.size(), 1);
  EXPECT_NEAR(
      edges[0].data.delta_R.angularDistance(Eigen::Quaterniond::Identity()),
      0.0,
      1e-12);
}

TEST(PreintegrateImuEdges, SkipsPairsNotCoveredByMeasurements) {
  ImuData imu_data;
  imu_data.measurements = MakeMeasurements(
      /*duration=*/1.0, /*rate=*/100.0, [](double) {
        return Eigen::Vector3d::Zero();
      });
  imu_data.frame_timestamps.emplace(1, TimestampFromSeconds(0.2));
  imu_data.frame_timestamps.emplace(2, TimestampFromSeconds(0.6));
  imu_data.frame_timestamps.emplace(3, TimestampFromSeconds(1.4));
  const std::vector<ImuEdge> edges =
      PreintegrateImuEdges(imu_data, {1, 2, 3}, ImuPreintegrationOptions());
  ASSERT_EQ(edges.size(), 1);
  EXPECT_EQ(edges[0].frame_id1, 1);
  EXPECT_EQ(edges[0].frame_id2, 2);
}

TEST(PreintegrateImuEdges, ReintegrateAtNewBias) {
  Eigen::Vector3d gyro(0.0, 0.0, 0.4);
  ImuData imu_data;
  imu_data.measurements = MakeMeasurements(
      /*duration=*/1.0, /*rate=*/200.0, [&](double) { return gyro; });
  imu_data.frame_timestamps.emplace(1, TimestampFromSeconds(0.1));
  imu_data.frame_timestamps.emplace(2, TimestampFromSeconds(0.6));
  std::vector<ImuEdge> edges =
      PreintegrateImuEdges(imu_data, {1, 2}, ImuPreintegrationOptions());
  ASSERT_EQ(edges.size(), 1);

  // Re-integrating with the true rate as gyro bias removes the rotation.
  Eigen::Vector6d biases = Eigen::Vector6d::Zero();
  biases.head<3>() = gyro;
  edges[0].integrator->Reintegrate(biases);
  edges[0].integrator->Update(&edges[0].data);
  EXPECT_NEAR(
      edges[0].data.delta_R.angularDistance(Eigen::Quaterniond::Identity()),
      0.0,
      1e-12);
  EXPECT_EQ(edges[0].data.biases, biases);
}

TEST(ComposePreintegratedImuData, MatchesPreintegrationOverBothIntervals) {
  // Varying rotation rate and acceleration, the split on an IMU sample.
  ImuData imu_data;
  std::vector<ImuMeasurement> ms;
  for (int i = 0; i <= 400; ++i) {
    const double t = i / 200.0;
    ms.emplace_back(
        TimestampFromSeconds(t),
        Eigen::Vector3d(0.3 * std::sin(t), 0.2, -0.4 * std::cos(2 * t)),
        Eigen::Vector3d(1 + 0.5 * std::sin(3 * t), -0.3, 9.81 + 0.2 * t));
  }
  imu_data.measurements = ImuMeasurements(std::move(ms));
  imu_data.frame_timestamps = {{1, TimestampFromSeconds(0.1)},
                               {2, TimestampFromSeconds(1.0)},
                               {3, TimestampFromSeconds(1.9)}};
  // Midpoint integration composes exactly. The bias Jacobians of RK4 are
  // approximate, so they would not match their composition.
  ImuPreintegrationOptions options;
  options.method = ImuIntegrationMethod::MIDPOINT;
  const std::vector<ImuEdge> split =
      PreintegrateImuEdges(imu_data, {1, 2, 3}, options);
  const std::vector<ImuEdge> whole =
      PreintegrateImuEdges(imu_data, {1, 3}, options);
  ASSERT_EQ(split.size(), 2);
  ASSERT_EQ(whole.size(), 1);

  const PreintegratedImuData composed =
      ComposePreintegratedImuData(split[0].data, split[1].data);
  const PreintegratedImuData& expected = whole[0].data;
  EXPECT_NEAR(composed.delta_t, expected.delta_t, 1e-12);
  EXPECT_NEAR(composed.delta_R.angularDistance(expected.delta_R), 0, 1e-9);
  EXPECT_LT((composed.delta_p - expected.delta_p).norm(), 1e-9);
  EXPECT_LT((composed.delta_v - expected.delta_v).norm(), 1e-9);
  const Eigen::Matrix<double, 15, 15> covariance_error =
      composed.covariance - expected.covariance;
  EXPECT_LT(covariance_error.norm(), 1e-9 * expected.covariance.norm());
  for (const auto& [actual, reference] :
       std::vector<std::pair<Eigen::Matrix3d, Eigen::Matrix3d>>{
           {composed.dR_dbg, expected.dR_dbg},
           {composed.dp_dbg, expected.dp_dbg},
           {composed.dp_dba, expected.dp_dba},
           {composed.dv_dbg, expected.dv_dbg},
           {composed.dv_dba, expected.dv_dba}}) {
    EXPECT_LT((actual - reference).norm(), 1e-9 * reference.norm());
  }
  EXPECT_TRUE(composed.sqrt_info.allFinite());
}

}  // namespace
}  // namespace colmap
