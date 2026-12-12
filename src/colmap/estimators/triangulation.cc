// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/estimators/triangulation.h"

#include "colmap/geometry/triangulation.h"
#include "colmap/optim/combination_sampler.h"
#include "colmap/optim/loransac.h"
#include "colmap/scene/projection.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/logging.h"

#include <algorithm>

#include <Eigen/Geometry>

namespace colmap {

TriangulationEstimator::TriangulationEstimator(double min_tri_angle,
                                               ResidualType residual_type)
    : min_tri_angle_(min_tri_angle), residual_type_(residual_type) {
  THROW_CHECK_GE(min_tri_angle, 0);
}

void TriangulationEstimator::Estimate(const std::vector<X_t>& point_data,
                                      const std::vector<Y_t>& pose_data,
                                      std::vector<M_t>* models) const {
  THROW_CHECK_GE(point_data.size(), 2);
  THROW_CHECK_EQ(point_data.size(), pose_data.size());
  THROW_CHECK(models != nullptr);

  models->clear();

  M_t xyz;
  if (point_data.size() == 2) {
    // More efficient closed-form solution for the two-view case.
    const bool all_cams_perspective =
        std::all_of(pose_data.begin(), pose_data.end(), [](const Y_t& pose) {
          return THROW_CHECK_NOTNULL(pose.camera)->IsPerspective();
        });
    if (all_cams_perspective) {
      if (!TriangulatePoint(
              pose_data[0].cam_from_world,
              pose_data[1].cam_from_world,
              Eigen::Vector2d(point_data[0].cam_ray.hnormalized()),
              Eigen::Vector2d(point_data[1].cam_ray.hnormalized()),
              &xyz)) {
        return;
      }
    } else {
      if (!TriangulatePoint(pose_data[0].cam_from_world,
                            pose_data[1].cam_from_world,
                            point_data[0].cam_ray,
                            point_data[1].cam_ray,
                            &xyz)) {
        return;
      }
    }

  } else {
    std::vector<Eigen::Matrix3x4d> cams_from_world(point_data.size());
    std::vector<Eigen::Vector3d> cam_rays(point_data.size());
    for (size_t i = 0; i < point_data.size(); ++i) {
      cams_from_world[i] = pose_data[i].cam_from_world;
      cam_rays[i] = point_data[i].cam_ray;
    }
    if (!TriangulateMultiViewPoint(
            span<const Eigen::Matrix3x4d>(cams_from_world.data(),
                                          cams_from_world.size()),
            span<const Eigen::Vector3d>(cam_rays.data(), cam_rays.size()),
            &xyz)) {
      return;
    }
  }

  // Cheirality. Perspective cameras require positive depth (the point in front
  // of the local +Z axis). Omnidirectional cameras (e.g. EQUIRECTANGULAR) have
  // no single front, but the point must still lie in the half-space the
  // observed bearing points toward.
  for (size_t i = 0; i < pose_data.size(); ++i) {
    if (pose_data[i].camera->IsPerspective()) {
      if (!HasPointPositiveDepth(pose_data[i].cam_from_world, xyz)) {
        return;
      }
    } else if ((pose_data[i].cam_from_world * xyz.homogeneous())
                   .dot(point_data[i].cam_ray) <= 0.0) {
      return;
    }
  }

  // Require a sufficient triangulation angle for at least one pair of views.
  for (size_t i = 0; i < pose_data.size(); ++i) {
    for (size_t j = 0; j < i; ++j) {
      if (CalculateTriangulationAngle(pose_data[i].proj_center,
                                      pose_data[j].proj_center,
                                      xyz) >= min_tri_angle_) {
        models->resize(1);
        (*models)[0] = xyz;
        return;
      }
    }
  }
}

void TriangulationEstimator::Residuals(const std::vector<X_t>& point_data,
                                       const std::vector<Y_t>& pose_data,
                                       const M_t& xyz,
                                       std::vector<double>* residuals) const {
  THROW_CHECK_EQ(point_data.size(), pose_data.size());

  residuals->resize(point_data.size());

  for (size_t i = 0; i < point_data.size(); ++i) {
    if (residual_type_ == ResidualType::REPROJECTION_ERROR) {
      (*residuals)[i] =
          CalculateSquaredReprojectionError(point_data[i].img_point,
                                            xyz,
                                            pose_data[i].cam_from_world,
                                            *pose_data[i].camera);
    } else if (residual_type_ == ResidualType::ANGULAR_ERROR) {
      const double angular_error = CalculateAngularReprojectionError(
          point_data[i].cam_ray, xyz, pose_data[i].cam_from_world);
      (*residuals)[i] = angular_error * angular_error;
    }
  }
}

bool EstimateTriangulation(const EstimateTriangulationOptions& options,
                           const std::vector<Eigen::Vector2d>& points,
                           const std::vector<Rigid3d>& cams_from_world,
                           const std::vector<Camera const*>& cameras,
                           std::vector<char>* inlier_mask,
                           Eigen::Vector3d* xyz) {
  THROW_CHECK_NOTNULL(inlier_mask);
  THROW_CHECK_NOTNULL(xyz);
  THROW_CHECK_GE(points.size(), 2);
  THROW_CHECK_EQ(points.size(), cams_from_world.size());
  THROW_CHECK_EQ(points.size(), cameras.size());
  options.Check();

  std::vector<TriangulationEstimator::PointData> point_data;
  point_data.reserve(points.size());
  std::vector<TriangulationEstimator::PoseData> pose_data;
  pose_data.reserve(points.size());
  std::vector<size_t> discarded_indices;
  for (size_t i = 0; i < points.size(); ++i) {
    const auto cam_ray = cameras[i]->CamRayFromImg(points[i]);
    if (!cam_ray) {
      discarded_indices.push_back(i);
      continue;
    }
    point_data.push_back({points[i], *cam_ray});
    pose_data.emplace_back(cams_from_world[i].ToMatrix(),
                           cams_from_world[i].TgtOriginInSrc(),
                           cameras[i]);
  }
  if (point_data.size() < TriangulationEstimator::kMinNumSamples) {
    return false;
  }

  // Robustly estimate track using LORANSAC.
  LORANSAC<TriangulationEstimator,
           TriangulationEstimator,
           InlierSupportMeasurer,
           CombinationSampler>
      ransac(
          options.ransac_options,
          TriangulationEstimator(options.min_tri_angle, options.residual_type),
          TriangulationEstimator(options.min_tri_angle, options.residual_type));
  auto report = ransac.Estimate(point_data, pose_data);
  if (!report.success) {
    return false;
  }

  if (discarded_indices.empty()) {
    *inlier_mask = std::move(report.inlier_mask);
  } else {
    inlier_mask->assign(points.size(), false);
    auto discarded = discarded_indices.begin();
    size_t kept = 0;
    for (size_t i = 0; i < points.size(); ++i) {
      if (discarded != discarded_indices.end() && *discarded == i) {
        ++discarded;
      } else {
        (*inlier_mask)[i] = report.inlier_mask[kept++];
      }
    }
  }
  *xyz = report.model;

  return report.success;
}

}  // namespace colmap
