// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/coordinate_frame.h"

#include "colmap/geometry/gps.h"
#include "colmap/geometry/pose.h"
#include "colmap/image/line.h"
#include "colmap/image/undistortion.h"
#include "colmap/math/math.h"
#include "colmap/optim/ransac.h"
#include "colmap/util/logging.h"
#include "colmap/util/misc.h"
#include "colmap/util/threading.h"

namespace colmap {
namespace {

Eigen::Vector3d FindBestConsensusAxis(const std::vector<Eigen::Vector3d>& axes,
                                      const double max_distance) {
  if (axes.empty()) {
    return Eigen::Vector3d::Zero();
  }

  std::vector<int> inlier_idxs;
  inlier_idxs.reserve(axes.size());

  std::vector<int> best_inlier_idxs;
  best_inlier_idxs.reserve(axes.size());

  double best_inlier_distance_sum = std::numeric_limits<double>::max();

  for (size_t i = 0; i < axes.size(); ++i) {
    const Eigen::Vector3d& ref_axis = axes[i];
    double inlier_distance_sum = 0;
    inlier_idxs.clear();
    for (size_t j = 0; j < axes.size(); ++j) {
      if (i == j) {
        inlier_idxs.push_back(j);
      } else {
        const double distance = 1 - ref_axis.dot(axes[j]);
        if (distance <= max_distance) {
          inlier_distance_sum += distance;
          inlier_idxs.push_back(j);
        }
      }
    }

    if (inlier_idxs.size() > best_inlier_idxs.size() ||
        (inlier_idxs.size() == best_inlier_idxs.size() &&
         inlier_distance_sum < best_inlier_distance_sum)) {
      best_inlier_distance_sum = inlier_distance_sum;
      best_inlier_idxs = inlier_idxs;
    }
  }

  if (best_inlier_idxs.empty()) {
    return Eigen::Vector3d::Zero();
  }

  Eigen::Vector3d best_axis(0, 0, 0);
  for (const auto idx : best_inlier_idxs) {
    best_axis += axes[idx];
  }
  best_axis /= best_inlier_idxs.size();

  return best_axis;
}

}  // namespace

Eigen::Vector3d EstimateGravityVectorFromImageOrientation(
    const Reconstruction& reconstruction, const double max_axis_distance) {
  std::vector<Eigen::Vector3d> downward_axes;
  downward_axes.reserve(reconstruction.NumRegImages());
  for (const auto image_id : reconstruction.RegImageIds()) {
    const auto& image = reconstruction.Image(image_id);
    downward_axes.push_back(
        image.CamFromWorld().rotation().toRotationMatrix().row(1));
  }
  return FindBestConsensusAxis(downward_axes, max_axis_distance);
}

#ifdef COLMAP_LSD_ENABLED

struct VanishingPointEstimator {
  // The line segments.
  using X_t = LineSegment;
  // The line representation of the segments.
  using Y_t = Eigen::Vector3d;
  // The vanishing point.
  using M_t = Eigen::Vector3d;

  // The minimum number of samples needed to estimate a model.
  static const int kMinNumSamples = 2;

  // Estimate the vanishing point from at least two line segments.
  static void Estimate(const std::vector<X_t>& line_segments,
                       const std::vector<Y_t>& lines,
                       std::vector<M_t>* models) {
    THROW_CHECK_EQ(line_segments.size(), 2);
    THROW_CHECK_EQ(lines.size(), 2);
    THROW_CHECK(models != nullptr);
    models->resize(1);
    (*models)[0] = lines[0].cross(lines[1]);
  }

  // Calculate the squared distance of each line segment's end point to the line
  // connecting the vanishing point and the midpoint of the line segment.
  static void Residuals(const std::vector<X_t>& line_segments,
                        const std::vector<Y_t>& lines,
                        const M_t& vanishing_point,
                        std::vector<double>* residuals) {
    residuals->resize(line_segments.size());

    // Parallel lines have a valid vanishing point with z == 0.
    if (vanishing_point.z() == 0 && (vanishing_point.head<2>().isZero(0.0) ||
                                     !vanishing_point.head<2>().allFinite())) {
      std::fill(residuals->begin(),
                residuals->end(),
                std::numeric_limits<double>::max());
      return;
    }

    for (size_t i = 0; i < lines.size(); ++i) {
      const Eigen::Vector3d midpoint =
          (0.5 * (line_segments[i].start + line_segments[i].end)).homogeneous();
      const Eigen::Vector3d connecting_line = midpoint.cross(vanishing_point);
      const double signed_distance =
          connecting_line.dot(line_segments[i].end.homogeneous()) /
          connecting_line.head<2>().norm();
      (*residuals)[i] = signed_distance * signed_distance;
    }
  }
};

Eigen::Matrix3d EstimateManhattanWorldFrame(
    const ManhattanWorldFrameEstimationOptions& options,
    const Reconstruction& reconstruction,
    const std::filesystem::path& image_path) {
  std::vector<Eigen::Vector3d> rightward_axes;
  std::vector<Eigen::Vector3d> downward_axes;

  // Reading, undistorting and line detection are independent per image and
  // do not draw random numbers, so they run in parallel. The vanishing point
  // estimation below uses RANSAC and therefore runs sequentially in image
  // order, which keeps the result independent of the number of threads.
  struct ImageLines {
    Camera undistorted_camera;
    std::vector<LineSegment> line_segments;
    std::vector<LineSegmentOrientation> line_orientations;
  };

  const std::vector<image_t> image_ids = reconstruction.RegImageIds();

  ThreadPool thread_pool(
      std::min(GetEffectiveNumThreads(options.num_threads),
               std::max(1, static_cast<int>(image_ids.size()))));
  std::vector<std::shared_future<ImageLines>> futures;
  futures.reserve(image_ids.size());
  for (const image_t image_id : image_ids) {
    futures.push_back(thread_pool.AddTask([&, image_id]() {
      const auto& image = reconstruction.Image(image_id);

      Bitmap bitmap;
      THROW_CHECK(bitmap.Read(image_path / image.Name()));

      UndistortCameraOptions undistortion_options;
      undistortion_options.max_image_size = options.max_image_size;

      ImageLines image_lines;
      Bitmap undistorted_bitmap;
      UndistortImage(undistortion_options,
                     bitmap,
                     *image.CameraPtr(),
                     &undistorted_bitmap,
                     &image_lines.undistorted_camera);

      image_lines.line_segments =
          DetectLineSegments(undistorted_bitmap, options.min_line_length);
      image_lines.line_orientations = ClassifyLineSegmentOrientations(
          image_lines.line_segments, options.line_orientation_tolerance);
      return image_lines;
    }));
  }

  for (size_t image_idx = 0; image_idx < image_ids.size(); ++image_idx) {
    const auto& image = reconstruction.Image(image_ids[image_idx]);

    LOG_HEADING1(StringPrintf("Processing image %s (%d / %d)",
                              image.Name().c_str(),
                              image_idx + 1,
                              image_ids.size()));

    ImageLines image_lines;
    try {
      image_lines = futures[image_idx].get();
    } catch (...) {
      // Cancel the remaining images and rethrow the failure of this one, as
      // the thread pool would otherwise abort on it when it is destroyed.
      try {
        thread_pool.Stop();
      } catch (const AggregateException&) {
      }
      throw;
    }
    // Release the shared state, so finished images do not accumulate.
    futures[image_idx] = {};
    const Camera& undistorted_camera = image_lines.undistorted_camera;
    const std::vector<LineSegment>& line_segments = image_lines.line_segments;
    const std::vector<LineSegmentOrientation>& line_orientations =
        image_lines.line_orientations;

    LOG(INFO) << StringPrintf(" %d", line_segments.size());

    std::vector<LineSegment> horizontal_line_segments;
    std::vector<LineSegment> vertical_line_segments;
    std::vector<Eigen::Vector3d> horizontal_lines;
    std::vector<Eigen::Vector3d> vertical_lines;
    for (size_t i = 0; i < line_segments.size(); ++i) {
      const auto& line_segment = line_segments[i];
      const Eigen::Vector3d line_segment_start =
          line_segment.start.homogeneous();
      const Eigen::Vector3d line_segment_end = line_segment.end.homogeneous();
      const Eigen::Vector3d line = line_segment_start.cross(line_segment_end);
      if (line_orientations[i] == LineSegmentOrientation::HORIZONTAL) {
        horizontal_line_segments.push_back(line_segment);
        horizontal_lines.push_back(line);
      } else if (line_orientations[i] == LineSegmentOrientation::VERTICAL) {
        vertical_line_segments.push_back(line_segment);
        vertical_lines.push_back(line);
      }
    }

    LOG(INFO) << StringPrintf(" (%d horizontal, %d vertical)",
                              horizontal_lines.size(),
                              vertical_lines.size());

    LOG(INFO) << "Estimating vanishing points...";

    RANSACOptions ransac_options;
    ransac_options.max_error = options.max_line_vp_distance;
    RANSAC<VanishingPointEstimator> ransac(ransac_options);
    const auto horizontal_report =
        ransac.Estimate(horizontal_line_segments, horizontal_lines);
    const auto vertical_report =
        ransac.Estimate(vertical_line_segments, vertical_lines);

    LOG(INFO) << StringPrintf(" (%d horizontal inliers, %d vertical inliers)",
                              horizontal_report.support.num_inliers,
                              vertical_report.support.num_inliers);

    LOG(INFO) << "Composing coordinate axes...";

    const Eigen::Matrix3d inv_calib_matrix =
        undistorted_camera.CalibrationMatrix().inverse();
    const Eigen::Quaterniond world_from_cam_rotation =
        image.CamFromWorld().rotation().inverse();

    if (horizontal_report.success) {
      Eigen::Vector3d horizontal_axis_in_world =
          world_from_cam_rotation *
          (inv_calib_matrix * horizontal_report.model).normalized();
      // Make sure all axes point into the same direction.
      if (rightward_axes.size() > 0 &&
          rightward_axes[0].dot(horizontal_axis_in_world) < 0) {
        horizontal_axis_in_world = -horizontal_axis_in_world;
      }
      rightward_axes.push_back(horizontal_axis_in_world);
      LOG(INFO) << "Horizontal: " << horizontal_axis_in_world.transpose();
    }

    if (vertical_report.success) {
      const Eigen::Vector3d vertical_axis_in_cam =
          (inv_calib_matrix * vertical_report.model).normalized();
      Eigen::Vector3d vertical_axis_in_world =
          (world_from_cam_rotation * vertical_axis_in_cam).normalized();
      // Make sure axis points downwards in the image, assuming that the image
      // was taken in upright orientation.
      if (vertical_axis_in_world.dot(Eigen::Vector3d(0, 1, 0)) < 0) {
        vertical_axis_in_world = -vertical_axis_in_world;
      }
      downward_axes.push_back(vertical_axis_in_world);
      LOG(INFO) << "Vertical: " << vertical_axis_in_world.transpose();
    }
  }

  LOG_HEADING1("Computing coordinate frame");

  Eigen::Matrix3d frame = Eigen::Matrix3d::Zero();

  if (rightward_axes.size() > 0) {
    frame.col(0) =
        FindBestConsensusAxis(rightward_axes, options.max_axis_distance);
  }

  LOG(INFO) << "Found rightward axis: " << frame.col(0).transpose();

  if (downward_axes.size() > 0) {
    frame.col(1) =
        FindBestConsensusAxis(downward_axes, options.max_axis_distance);
  }

  LOG(INFO) << "Found downward axis: " << frame.col(1).transpose();

  if (rightward_axes.size() > 0 && downward_axes.size() > 0) {
    frame.col(2) = frame.col(0).cross(frame.col(1));
    Eigen::JacobiSVD<Eigen::Matrix3d> svd(
        frame, Eigen::ComputeFullV | Eigen::ComputeFullU);
    const Eigen::Matrix3d orthonormal_frame =
        svd.matrixU() * Eigen::Matrix3d::Identity() * svd.matrixV().transpose();
    frame = orthonormal_frame;
  }

  LOG(INFO) << "Found orthonormal frame:\n" << frame;

  return frame;
}
#endif

void AlignToPrincipalPlane(Reconstruction* reconstruction,
                           Sim3d* aligned_from_original) {
  THROW_CHECK_GT(reconstruction->NumRegFrames(), 0);

  // Perform SVD on the 3D points to estimate the ground plane basis
  const Eigen::Vector3d centroid = reconstruction->ComputeCentroid(0.0, 1.0);
  Eigen::MatrixXd normalized_points3D(3, reconstruction->NumPoints3D());
  int pidx = 0;
  for (const auto& point : reconstruction->Points3D()) {
    normalized_points3D.col(pidx++) = point.second.xyz - centroid;
  }
#if EIGEN_VERSION_AT_LEAST(5, 0, 0)
  const Eigen::Matrix3d basis =
      normalized_points3D.jacobiSvd<Eigen::ComputeThinU | Eigen::ComputeThinV>()
          .matrixU();
#else
  const Eigen::Matrix3d basis =
      normalized_points3D.jacobiSvd(Eigen::ComputeThinU | Eigen::ComputeThinV)
          .matrixU();
#endif
  Eigen::Matrix3d rot_mat;
  rot_mat << basis.col(0), basis.col(1), basis.col(0).cross(basis.col(1));
  rot_mat.transposeInPlace();

  *aligned_from_original =
      Sim3d(1.0, Eigen::Quaterniond(rot_mat), -rot_mat * centroid);

  // If camera plane ends up below ground then flip basis vectors.
  const Frame& frame0 =
      reconstruction->Frame(reconstruction->RegFrameIds().front());
  const auto frame0_image_ids = frame0.ImageIds();
  THROW_CHECK(frame0_image_ids.begin() != frame0_image_ids.end());
  const Rigid3d cam0_from_aligned_world = TransformCameraWorld(
      *aligned_from_original,
      reconstruction->Image(frame0_image_ids.begin()->id).CamFromWorld());
  if (Inverse(cam0_from_aligned_world).translation().z() < 0.0) {
    rot_mat << basis.col(0), -basis.col(1), basis.col(0).cross(-basis.col(1));
    rot_mat.transposeInPlace();
    *aligned_from_original =
        Sim3d(1.0, Eigen::Quaterniond(rot_mat), -rot_mat * centroid);
  }

  reconstruction->Transform(*aligned_from_original);
}

void AlignToENUPlane(Reconstruction* reconstruction,
                     Sim3d* aligned_from_original,
                     bool unscaled) {
  const Eigen::Vector3d centroid = reconstruction->ComputeCentroid(0.0, 1.0);
  GPSTransform gps_tform;
  const Eigen::Vector3d ell_centroid =
      gps_tform.ECEFToEllipsoid({centroid}).at(0);

  // Create rotation matrix from ECEF to ENU coordinates
  const double sin_lat = std::sin(DegToRad(ell_centroid(0)));
  const double sin_lon = std::sin(DegToRad(ell_centroid(1)));
  const double cos_lat = std::cos(DegToRad(ell_centroid(0)));
  const double cos_lon = std::cos(DegToRad(ell_centroid(1)));

  // Create ECEF to ENU rotation matrix
  Eigen::Matrix3d rot_mat;
  rot_mat << -sin_lon, cos_lon, 0, -cos_lon * sin_lat, -sin_lon * sin_lat,
      cos_lat, cos_lon * cos_lat, sin_lon * cos_lat, sin_lat;

  const double scale = unscaled ? 1.0 / aligned_from_original->scale() : 1.0;
  *aligned_from_original =
      Sim3d(scale, Eigen::Quaterniond(rot_mat), -scale * rot_mat * centroid);
  reconstruction->Transform(*aligned_from_original);
}

}  // namespace colmap
