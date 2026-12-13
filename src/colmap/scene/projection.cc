// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/projection.h"

#include "colmap/geometry/triangulation.h"

#include <cmath>
#include <limits>

namespace colmap {
namespace {

// Pixel reprojection error is ill-defined for equirectangular (e.g.
// EQUIRECTANGULAR) cameras: the azimuth is discontinuous at the ±π seam and its
// pixel scale diverges towards the poles (azimuth pixels grow as
// 1/cos(elevation)). Instead measure the angular error between the observed
// bearing and the 3D point and convert it to an equivalent pixel error at the
// equator, consistent with the model's pixel<->angle scale used by
// CamFromImgThreshold. This makes the (squared) error continuous across the
// seam and uniform over the sphere.
double SquaredSphericalReprojectionError(const double angular_error,
                                         const Camera& camera) {
  const double pixels_per_radian =
      static_cast<double>(camera.width) / (2.0 * EIGEN_PI);
  const double pixel_error = angular_error * pixels_per_radian;
  return pixel_error * pixel_error;
}

}  // namespace

double CalculateSquaredReprojectionError(const Eigen::Vector2d& point2D,
                                         const Eigen::Vector3d& point3D,
                                         const Rigid3d& cam_from_world,
                                         const Camera& camera) {
  if (camera.IsSpherical()) {
    return SquaredSphericalReprojectionError(
        CalculateAngularReprojectionError(
            point2D, point3D, cam_from_world, camera),
        camera);
  }
  const std::optional<Eigen::Vector2d> proj_point2D =
      camera.ImgFromCam(cam_from_world * point3D);
  if (!proj_point2D) {
    return std::numeric_limits<double>::max();
  }
  return (*proj_point2D - point2D).squaredNorm();
}

double CalculateSquaredReprojectionError(
    const Eigen::Vector2d& point2D,
    const Eigen::Vector3d& point3D,
    const Eigen::Matrix3x4d& cam_from_world,
    const Camera& camera) {
  if (camera.IsSpherical()) {
    return SquaredSphericalReprojectionError(
        CalculateAngularReprojectionError(
            point2D, point3D, cam_from_world, camera),
        camera);
  }
  const std::optional<Eigen::Vector2d> proj_point2D =
      camera.ImgFromCam(cam_from_world * point3D.homogeneous());
  if (!proj_point2D) {
    return std::numeric_limits<double>::max();
  }
  return (*proj_point2D - point2D).squaredNorm();
}

double CalculateAngularReprojectionError(const Eigen::Vector2d& point2D,
                                         const Eigen::Vector3d& point3D,
                                         const Rigid3d& cam_from_world,
                                         const Camera& camera) {
  // Use the 3D bearing (full sphere) rather than the 2D CamFromImg, which
  // cannot represent back-hemisphere rays of omnidirectional (e.g.
  // EQUIRECTANGULAR) cameras. Identical to the legacy path for perspective
  // cameras.
  const std::optional<Eigen::Vector3d> cam_ray = camera.CamRayFromImg(point2D);
  if (!cam_ray) {
    return EIGEN_PI;
  }
  return CalculateAngularReprojectionError(*cam_ray, point3D, cam_from_world);
}

double CalculateAngularReprojectionError(
    const Eigen::Vector2d& point2D,
    const Eigen::Vector3d& point3D,
    const Eigen::Matrix3x4d& cam_from_world,
    const Camera& camera) {
  const std::optional<Eigen::Vector3d> cam_ray = camera.CamRayFromImg(point2D);
  if (!cam_ray) {
    return EIGEN_PI;
  }
  return CalculateAngularReprojectionError(*cam_ray, point3D, cam_from_world);
}

double CalculateAngularReprojectionError(const Eigen::Vector3d& cam_ray,
                                         const Eigen::Vector3d& point3D,
                                         const Rigid3d& cam_from_world) {
  const Eigen::Vector3d point3D_in_cam = cam_from_world * point3D;
  if (!point3D_in_cam.allFinite() || point3D_in_cam.isZero(0)) {
    return EIGEN_PI;
  }
  return CalculateAngleBetweenVectors(cam_ray, point3D_in_cam);
}

double CalculateAngularReprojectionError(
    const Eigen::Vector3d& cam_ray,
    const Eigen::Vector3d& point3D,
    const Eigen::Matrix3x4d& cam_from_world) {
  const Eigen::Vector3d point3D_in_cam = cam_from_world * point3D.homogeneous();
  if (!point3D_in_cam.allFinite() || point3D_in_cam.isZero(0)) {
    return EIGEN_PI;
  }
  return CalculateAngleBetweenVectors(cam_ray, point3D_in_cam);
}

bool HasPointPositiveDepth(const Eigen::Matrix3x4d& cam_from_world,
                           const Eigen::Vector3d& point3D) {
  return cam_from_world.row(2).dot(point3D.homogeneous()) >=
         std::numeric_limits<double>::epsilon();
}

}  // namespace colmap
