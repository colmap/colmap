// SPDX-License-Identifier: BSD-3-Clause

// Synthetic visual-inertial scenes for the IMU tests (test-only, header-only).

#pragma once

#include "colmap/geometry/essential_matrix.h"
#include "colmap/geometry/pose.h"
#include "colmap/inertial/imu_edges.h"
#include "colmap/inertial/preintegration.h"
#include "colmap/math/math.h"
#include "colmap/math/random.h"
#include "colmap/scene/database.h"
#include "colmap/scene/imu.h"
#include "colmap/scene/reconstruction.h"
#include "colmap/util/timestamp.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

namespace colmap {
namespace imu_testing {

// Draws the components one after the other: inside a single constructor call,
// the evaluation order of the arguments, and so the noise, would depend on the
// compiler.
inline Eigen::Vector2d RandomGaussianVector2d(double stddev) {
  Eigen::Vector2d v;
  for (int i = 0; i < 2; ++i) v(i) = RandomGaussian<double>(0, stddev);
  return v;
}

inline Eigen::Vector3d RandomGaussianVector3d(double stddev) {
  Eigen::Vector3d v;
  for (int i = 0; i < 3; ++i) v(i) = RandomGaussian<double>(0, stddev);
  return v;
}

inline constexpr double kGravityMagnitude = 9.81;

// Continuous, metric world_from_imu trajectory along a corridor (x axis) with
// varying forward speed, lateral sway, walking-like vertical bobbing (1.8 Hz)
// and yaw/pitch/roll oscillations, so that metric scale and gravity are
// observable.
struct ImuTrajectory {
  static constexpr double kBobFrequency = 2 * EIGEN_PI * 1.8;
  static constexpr double kSwayFrequency = 2 * EIGEN_PI * 0.9;
  Eigen::Vector3d Position(double t) const {
    return Eigen::Vector3d(
        1.0 * t + 0.6 * std::sin(0.8 * t),
        0.5 * std::sin(0.6 * t) + 0.03 * std::sin(kSwayFrequency * t),
        0.15 * std::sin(1.7 * t) + 0.02 * std::sin(kBobFrequency * t));
  }
  Eigen::Vector3d Acceleration(double t) const {
    return Eigen::Vector3d(
        -0.6 * 0.64 * std::sin(0.8 * t),
        -0.5 * 0.36 * std::sin(0.6 * t) - 0.03 * kSwayFrequency *
                                              kSwayFrequency *
                                              std::sin(kSwayFrequency * t),
        -0.15 * 2.89 * std::sin(1.7 * t) -
            0.02 * kBobFrequency * kBobFrequency * std::sin(kBobFrequency * t));
  }
  Eigen::Vector3d Velocity(double t) const {
    return Eigen::Vector3d(
        1.0 + 0.6 * 0.8 * std::cos(0.8 * t),
        0.5 * 0.6 * std::cos(0.6 * t) +
            0.03 * kSwayFrequency * std::cos(kSwayFrequency * t),
        0.15 * 1.7 * std::cos(1.7 * t) +
            0.02 * kBobFrequency * std::cos(kBobFrequency * t));
  }
  Eigen::Quaterniond WorldFromImu(double t) const {
    return Eigen::Quaterniond(
        Eigen::AngleAxisd(0.4 * std::sin(0.3 * t), Eigen::Vector3d::UnitZ()) *
        Eigen::AngleAxisd(0.1 * std::sin(0.7 * t), Eigen::Vector3d::UnitY()) *
        Eigen::AngleAxisd(0.1 * std::sin(0.9 * t), Eigen::Vector3d::UnitX()));
  }
  // Body-frame angular velocity by central differences.
  Eigen::Vector3d AngularVelocity(double t) const {
    constexpr double kStep = 1e-5;
    const Eigen::Quaterniond delta =
        WorldFromImu(t - kStep).conjugate() * WorldFromImu(t + kStep);
    const Eigen::AngleAxisd angle_axis(delta);
    return angle_axis.angle() * angle_axis.axis() / (2 * kStep);
  }
};

struct SyntheticImuSceneOptions {
  double duration = 40;         // [s]
  double frame_interval = 0.2;  // [s]
  double imu_rate = 200;        // [Hz]
  double accel_noise_density = 0.003;
  double gyro_noise_density = 0.0005;
  double accel_random_walk = 0.0013;
  double gyro_random_walk = 0.0004;
  Eigen::Vector3d accel_bias = Eigen::Vector3d(0.02, -0.01, 0.03);
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
  double pixel_noise = 1.0;
  double max_view_distance = 5.0;
  int num_points = 4000;
  // Section of the corridor with few points (e.g., a dark room), which lets
  // the vision-only scale drift between the two ends.
  double sparse_begin_x = 16;
  double sparse_end_x = 22;
  double sparse_density = 0.03;
  // Minimum time between the frames with an IMU state (SelectImuStateFrames).
  double state_time_step = 0;
};

struct SyntheticImuScene {
  // Metric ground truth with a two-camera rig.
  Reconstruction gt;
  ImuData imu_data;
  RigImuEdges rig_imu_edges;
  // Frames in temporal order.
  std::vector<frame_t> frame_ids;
};

inline SyntheticImuScene CreateSyntheticImuScene(
    const SyntheticImuSceneOptions& options) {
  SetPRNGSeed(1);
  const ImuTrajectory trajectory;
  SyntheticImuScene scene;

  // Camera optical axis along the IMU x axis (forward), image y down.
  Eigen::Matrix3d imu_from_cam_rotation;
  imu_from_cam_rotation << 0, 0, 1, -1, 0, 0, 0, -1, 0;
  // The reference camera defines the rig frame.
  const Rigid3d imu_from_rig(
      Eigen::Quaterniond(imu_from_cam_rotation) *
          Eigen::Quaterniond(
              Eigen::AngleAxisd(0.05, Eigen::Vector3d(1, 2, 3).normalized())),
      Eigen::Vector3d(0.05, -0.03, 0.08));

  // Two-camera rig (front/back), metric and fixed.
  Reconstruction& gt = scene.gt;
  for (camera_t camera_id : {1, 2}) {
    gt.AddCamera(Camera::CreateFromModelName(
        camera_id, "SIMPLE_PINHOLE", 300, 800, 600, CameraSource::USER));
  }
  Rig rig;
  rig.SetRigId(1);
  rig.AddRefSensor(gt.Camera(1).SensorId());
  const Rigid3d cam2_from_cam1(
      Eigen::Quaterniond(Eigen::AngleAxisd(EIGEN_PI, Eigen::Vector3d::UnitY())),
      Eigen::Vector3d(0, 0, 0.03));
  rig.AddSensor(gt.Camera(2).SensorId(), cam2_from_cam1);
  gt.AddRig(rig);

  // Corridor points on walls, floor and ceiling.
  const double x_min = -6;
  const double x_max = trajectory.Position(options.duration).x() + 6;
  std::vector<Eigen::Vector3d> points;
  while (static_cast<int>(points.size()) < options.num_points) {
    const double x = RandomUniformReal<double>(x_min, x_max);
    if (x > options.sparse_begin_x && x < options.sparse_end_x &&
        RandomUniformReal<double>(0, 1) > options.sparse_density) {
      continue;
    }
    const double u = RandomUniformReal<double>(-1, 1);
    const int side = RandomUniformInteger<int>(0, 3);
    Eigen::Vector3d point;
    if (side == 0) point = Eigen::Vector3d(x, -2.5, 2 * u + 0.5);
    if (side == 1) point = Eigen::Vector3d(x, 2.5, 2 * u + 0.5);
    if (side == 2) point = Eigen::Vector3d(x, 2.5 * u, -1.5);
    if (side == 3) point = Eigen::Vector3d(x, 2.5 * u, 2.5);
    points.push_back(point);
  }

  // Frames and observations.
  const int num_frames =
      static_cast<int>(options.duration / options.frame_interval) + 1;
  std::map<int, std::vector<std::pair<image_t, Eigen::Vector2d>>>
      observations_per_point;
  std::vector<Image> images;
  for (int frame_idx = 0; frame_idx < num_frames; ++frame_idx) {
    const double t = frame_idx * options.frame_interval;
    const Rigid3d world_from_imu(trajectory.WorldFromImu(t),
                                 trajectory.Position(t));
    const Rigid3d rig_from_world = Inverse(world_from_imu * imu_from_rig);
    Frame frame;
    frame.SetFrameId(frame_idx + 1);
    frame.SetRigId(rig.RigId());
    frame.SetRigFromWorld(rig_from_world);
    for (camera_t camera_id : {1, 2}) {
      const image_t image_id = 2 * frame_idx + camera_id;
      Image& image = images.emplace_back();
      image.SetImageId(image_id);
      image.SetCameraId(camera_id);
      image.SetFrameId(frame.FrameId());
      image.SetName(std::to_string(image_id));
      frame.AddDataId(image.DataId());
      const Rigid3d cam_from_world =
          camera_id == 1 ? rig_from_world : cam2_from_cam1 * rig_from_world;
      const Camera& camera = gt.Camera(camera_id);
      for (size_t point_idx = 0; point_idx < points.size(); ++point_idx) {
        const Eigen::Vector3d point_in_cam = cam_from_world * points[point_idx];
        if (point_in_cam.z() < 0.1 ||
            point_in_cam.norm() > options.max_view_distance) {
          continue;
        }
        const std::optional<Eigen::Vector2d> xy =
            camera.ImgFromCam(point_in_cam);
        if (!xy || xy->x() < 0 || xy->y() < 0 || xy->x() > camera.width ||
            xy->y() > camera.height) {
          continue;
        }
        const Eigen::Vector2d noise =
            RandomGaussianVector2d(options.pixel_noise);
        observations_per_point[point_idx].emplace_back(image_id, *xy + noise);
      }
    }
    gt.AddFrame(frame);
    scene.frame_ids.push_back(frame.FrameId());
    scene.imu_data.frame_timestamps.emplace(
        frame.FrameId(), static_cast<timestamp_t>(std::llround(t * 1e9)));
  }

  std::map<image_t, std::vector<Point2D>> points2D_per_image;
  for (const auto& [point_idx, observations] : observations_per_point) {
    if (observations.size() < 3) continue;
    const point3D_t point3D_id = gt.AddPoint3D(points[point_idx], Track());
    for (const auto& [image_id, xy] : observations) {
      auto& points2D = points2D_per_image[image_id];
      Point2D& point2D = points2D.emplace_back();
      point2D.xy = xy;
      point2D.point3D_id = point3D_id;
      gt.Point3D(point3D_id).track.AddElement(image_id, points2D.size() - 1);
    }
  }
  for (Image& image : images) {
    image.SetPoints2D(points2D_per_image[image.ImageId()]);
    gt.AddImage(image);
  }

  // IMU measurements.
  ImuData& imu_data = scene.imu_data;
  imu_data.rig_id = rig.RigId();
  imu_data.imu_from_rig = imu_from_rig;
  imu_data.calib.accel_noise_density = options.accel_noise_density;
  imu_data.calib.gyro_noise_density = options.gyro_noise_density;
  imu_data.calib.bias_accel_random_walk_sigma = options.accel_random_walk;
  imu_data.calib.bias_gyro_random_walk_sigma = options.gyro_random_walk;
  imu_data.calib.gravity_magnitude = kGravityMagnitude;
  imu_data.calib.imu_rate = options.imu_rate;
  const Eigen::Vector3d gravity(0, 0, -kGravityMagnitude);
  const double imu_dt = 1.0 / options.imu_rate;
  const double accel_stddev = options.accel_noise_density / std::sqrt(imu_dt);
  const double gyro_stddev = options.gyro_noise_density / std::sqrt(imu_dt);
  std::vector<ImuMeasurement> samples;
  const int num_samples =
      static_cast<int>(std::round(options.duration * options.imu_rate)) + 1;
  for (int i = 0; i < num_samples; ++i) {
    const double t = i * imu_dt;
    const Eigen::Vector3d accel = trajectory.WorldFromImu(t).conjugate() *
                                      (trajectory.Acceleration(t) - gravity) +
                                  options.accel_bias +
                                  RandomGaussianVector3d(accel_stddev);
    const Eigen::Vector3d gyro = trajectory.AngularVelocity(t) +
                                 options.gyro_bias +
                                 RandomGaussianVector3d(gyro_stddev);
    samples.emplace_back(
        static_cast<timestamp_t>(std::llround(t * 1e9)), gyro, accel);
  }
  imu_data.measurements = ImuMeasurements(samples);

  ImuPreintegrationOptions preintegration_options;
  preintegration_options.method = ImuIntegrationMethod::MIDPOINT;
  scene.rig_imu_edges.rig_id = rig.RigId();
  scene.rig_imu_edges.imu_from_rig = imu_from_rig;
  scene.rig_imu_edges.edges = PreintegrateImuEdges(
      imu_data,
      SelectImuStateFrames(imu_data, scene.frame_ids, options.state_time_step),
      preintegration_options);
  return scene;
}

// GT rotations (optionally perturbed, as after rotation averaging), unknown
// translations.
inline Reconstruction RotationsOnly(const Reconstruction& gt,
                                    double rotation_noise_deg = 0) {
  Reconstruction reconstruction = gt;
  for (const auto& [frame_id, _] : reconstruction.Frames()) {
    Frame& frame = reconstruction.Frame(frame_id);
    Eigen::Quaterniond rotation = frame.RigFromWorld().rotation();
    if (rotation_noise_deg > 0) {
      const Eigen::Vector3d noise =
          RandomGaussianVector3d(DegToRad(rotation_noise_deg));
      rotation = QuaternionFromAngleAxis(noise) * rotation;
    }
    frame.SetRigFromWorld(Rigid3d(rotation, Eigen::Vector3d::Zero()));
  }
  return reconstruction;
}

struct ScaleStats {
  // metric_from_estimate over all frames.
  double global_scale = 0;
  // Relative spread (max - min) of the per-segment scales.
  double segment_scale_spread = 0;
  // Over all frame pairs (k, k + baseline): estimated / GT distance divided
  // by the global scale, minus 1. Max absolute value and RMS.
  double baseline_scale_max_error = 0;
  double baseline_scale_rms_error = 0;
};

// Least-squares scale between centered trajectories (both share the world
// rotation because global positioning keeps the given rotations).
inline double FitScale(const std::vector<Eigen::Vector3d>& estimate,
                       const std::vector<Eigen::Vector3d>& gt) {
  Eigen::Vector3d mean_estimate = Eigen::Vector3d::Zero();
  Eigen::Vector3d mean_gt = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < estimate.size(); ++i) {
    mean_estimate += estimate[i];
    mean_gt += gt[i];
  }
  mean_estimate /= estimate.size();
  mean_gt /= gt.size();
  double numerator = 0;
  double denominator = 0;
  for (size_t i = 0; i < estimate.size(); ++i) {
    numerator += (estimate[i] - mean_estimate).dot(gt[i] - mean_gt);
    denominator += (estimate[i] - mean_estimate).squaredNorm();
  }
  return numerator / denominator;
}

inline ScaleStats ComputeScaleStats(const Reconstruction& estimate,
                                    const Reconstruction& gt,
                                    int segment_length,
                                    int baseline_length) {
  std::vector<Eigen::Vector3d> estimate_centers;
  std::vector<Eigen::Vector3d> gt_centers;
  std::vector<frame_t> frame_ids;
  for (const auto& [frame_id, _] : gt.Frames()) frame_ids.push_back(frame_id);
  std::sort(frame_ids.begin(), frame_ids.end());
  for (const frame_t frame_id : frame_ids) {
    estimate_centers.push_back(
        estimate.Frame(frame_id).RigFromWorld().TgtOriginInSrc());
    gt_centers.push_back(gt.Frame(frame_id).RigFromWorld().TgtOriginInSrc());
  }
  ScaleStats stats;
  stats.global_scale = FitScale(estimate_centers, gt_centers);
  std::vector<double> segment_scales;
  for (size_t begin = 0; begin + segment_length <= frame_ids.size();
       begin += segment_length) {
    segment_scales.push_back(
        FitScale({estimate_centers.begin() + begin,
                  estimate_centers.begin() + begin + segment_length},
                 {gt_centers.begin() + begin,
                  gt_centers.begin() + begin + segment_length}) /
        stats.global_scale);
  }
  const auto [min_it, max_it] =
      std::minmax_element(segment_scales.begin(), segment_scales.end());
  stats.segment_scale_spread = *max_it - *min_it;

  double sum_squared = 0;
  int num_baselines = 0;
  for (size_t k = 0; k + baseline_length < frame_ids.size(); ++k) {
    const double ratio =
        stats.global_scale *
            (estimate_centers[k + baseline_length] - estimate_centers[k])
                .norm() /
            (gt_centers[k + baseline_length] - gt_centers[k]).norm() -
        1;
    stats.baseline_scale_max_error =
        std::max(stats.baseline_scale_max_error, std::abs(ratio));
    sum_squared += ratio * ratio;
    ++num_baselines;
  }
  stats.baseline_scale_rms_error = std::sqrt(sum_squared / num_baselines);
  return stats;
}

// Writes the cameras, rig, frames and images of the reconstruction to the
// database, with matches and calibrated two-view geometries between the images
// that share at least `min_num_matches` points.
inline void WriteSceneToDatabase(const Reconstruction& reconstruction,
                                 int min_num_matches,
                                 Database& database) {
  for (const auto& [_, camera] : reconstruction.Cameras()) {
    database.WriteCamera(camera, /*use_camera_id=*/true);
  }
  for (const auto& [_, rig] : reconstruction.Rigs()) {
    database.WriteRig(rig, /*use_rig_id=*/true);
  }
  for (const auto& [_, frame] : reconstruction.Frames()) {
    database.WriteFrame(frame, /*use_frame_id=*/true);
  }
  std::map<image_t, std::map<point3D_t, point2D_t>> observations;
  for (const auto& [image_id, image] : reconstruction.Images()) {
    database.WriteImage(image, /*use_image_id=*/true);
    FeatureKeypoints keypoints;
    for (point2D_t idx = 0; idx < image.NumPoints2D(); ++idx) {
      const Point2D& point2D = image.Point2D(idx);
      keypoints.emplace_back(point2D.xy.x(), point2D.xy.y());
      if (point2D.HasPoint3D()) {
        observations[image_id][point2D.point3D_id] = idx;
      }
    }
    database.WriteKeypoints(image_id, keypoints);
  }
  for (auto it1 = observations.begin(); it1 != observations.end(); ++it1) {
    for (auto it2 = std::next(it1); it2 != observations.end(); ++it2) {
      TwoViewGeometry two_view_geometry;
      for (const auto& [point3D_id, idx1] : it1->second) {
        const auto match = it2->second.find(point3D_id);
        if (match != it2->second.end()) {
          two_view_geometry.inlier_matches.emplace_back(idx1, match->second);
        }
      }
      if (two_view_geometry.inlier_matches.size() <
          static_cast<size_t>(min_num_matches)) {
        continue;
      }
      two_view_geometry.config = TwoViewGeometry::CALIBRATED;
      two_view_geometry.cam2_from_cam1 =
          reconstruction.Image(it2->first).CamFromWorld() *
          Inverse(reconstruction.Image(it1->first).CamFromWorld());
      two_view_geometry.E =
          EssentialMatrixFromPose(*two_view_geometry.cam2_from_cam1);
      database.WriteMatches(
          it1->first, it2->first, two_view_geometry.inlier_matches);
      database.WriteTwoViewGeometry(it1->first, it2->first, two_view_geometry);
    }
  }
}

}  // namespace imu_testing
}  // namespace colmap
