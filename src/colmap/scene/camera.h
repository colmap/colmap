// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "colmap/geometry/pose.h"
#include "colmap/sensor/models.h"
#include "colmap/util/eigen_alignment.h"
#include "colmap/util/enum_utils.h"
#include "colmap/util/logging.h"
#include "colmap/util/types.h"

#include <vector>

#include <Eigen/Geometry>

namespace colmap {

// Default plausibility bounds for camera intrinsics, shared by the
// incremental mapper, bundle adjustment, and single-view calibration options
// as `HasBogusParams` thresholds. Focal length ratios are relative to the
// maximum image dimension and correspond to opening angles of ~130 and ~5
// degrees; distortion parameters are bounded in absolute value.
constexpr double kDefaultMinFocalLengthRatio = 0.1;
constexpr double kDefaultMaxFocalLengthRatio = 10.0;
constexpr double kDefaultMaxExtraParam = 1.0;

// Camera calibration source indicating origin of intrinsics.
#ifdef __CUDACC__
enum class CameraSource {
  BEST = -1,
  UNKNOWN = 0,
  USER = 1,
  GUESS = 2,
  EXIF = 3,
  SINGLE_VIEW = 4,
  VIEW_GRAPH = 5,
};
#else
MAKE_ENUM_CLASS_OVERLOAD_STREAM(CameraSource,
                                -1,
                                BEST,
                                UNKNOWN,
                                USER,
                                GUESS,
                                EXIF,
                                SINGLE_VIEW,
                                VIEW_GRAPH);
#endif

// Returns the reliability priority of a camera calibration source (higher is
// more reliable). Decouples the persisted enum integer values from their
// priority ranking.
constexpr int CameraSourcePriority(CameraSource source) {
  switch (source) {
    case CameraSource::UNKNOWN:
      return 0;
    case CameraSource::GUESS:
      return 1;
    case CameraSource::EXIF:
      return 2;
    case CameraSource::SINGLE_VIEW:
      return 3;
    case CameraSource::VIEW_GRAPH:
      return 4;
    case CameraSource::USER:
      return 5;
    case CameraSource::BEST:
      break;
  }
  return -1;
}

// Camera class that holds the intrinsic parameters. Cameras may be shared
// between multiple images, e.g., if the same "physical" camera took multiple
// pictures with the exact same lens and intrinsics (focal length, etc.).
// This class has a specific distortion model defined by a camera model class.
struct Camera {
  // The unique identifier of the camera.
  camera_t camera_id = kInvalidCameraId;

  // The identifier of the camera model.
  CameraModelId model_id = CameraModelId::kInvalid;

  // The dimensions of the image, 0 if not initialized.
  size_t width = 0;
  size_t height = 0;

  // The focal length, principal point, and extra parameters. If the camera
  // model is not specified, this vector is empty.
  std::vector<double> params;

  // The origin / source of the camera calibration parameters.
  CameraSource source = CameraSource::UNKNOWN;

  // Whether there is a good prior for the focal length, e.g. manually provided,
  // extracted from EXIF, or from view graph calibration.
  inline bool HasPriorFocalLength() const {
    return CameraSourcePriority(source) >
           CameraSourcePriority(CameraSource::GUESS);
  }

  // Initialize parameters for given camera model and focal length, and set
  // the principal point to be the image center.
  static Camera CreateFromModelId(camera_t camera_id,
                                  CameraModelId model_id,
                                  double focal_length,
                                  size_t width,
                                  size_t height,
                                  CameraSource source = CameraSource::UNKNOWN);
  static Camera CreateFromModelName(
      camera_t camera_id,
      const std::string& model_name,
      double focal_length,
      size_t width,
      size_t height,
      CameraSource source = CameraSource::UNKNOWN);

  inline const std::string& ModelName() const;

  inline sensor_t SensorId() const;

  // Access focal length parameters.
  double MeanFocalLength() const;
  inline double FocalLength() const;
  inline double FocalLengthX() const;
  inline double FocalLengthY() const;
  inline void SetFocalLength(double f);
  inline void SetFocalLengthX(double fx);
  inline void SetFocalLengthY(double fy);

  // Access principal point parameters. Only works if there are two
  // principal point parameters.
  inline double PrincipalPointX() const;
  inline double PrincipalPointY() const;
  inline Eigen::Vector2d PrincipalPoint() const;
  inline void SetPrincipalPointX(double cx);
  inline void SetPrincipalPointY(double cy);

  // Get the indices of the parameter groups in the parameter vector.
  inline span<const size_t> FocalLengthIdxs() const;
  inline span<const size_t> PrincipalPointIdxs() const;
  inline span<const size_t> ExtraParamsIdxs() const;
  inline span<const size_t> MetaDataParamsIdxs() const;

  // Get intrinsic calibration matrix composed from focal length and principal
  // point parameters, excluding distortion parameters. The skew of the
  // SKEWED_PINHOLE model is part of the matrix.
  //
  // This is the affine part of the projection, which is a projective camera
  // matrix only for pinhole models. For fisheye models the normalized
  // coordinates are angular, so callers relying on x ~ K * [R | t] * X must
  // restrict themselves to IsPerspectivePinhole() cameras.
  Eigen::Matrix3d CalibrationMatrix() const;

  // Get human-readable information about the parameter vector ordering.
  inline const std::string& ParamsInfo() const;

  // Concatenate parameters as comma-separated list.
  std::string ParamsToString() const;

  // Set camera parameters from comma-separated list.
  bool SetParamsFromString(const std::string& string);

  // Check whether parameters are valid, i.e. the parameter vector has
  // the correct dimensions that match the specified camera model and
  // contains only finite values.
  inline bool VerifyParams() const;

  // Check whether camera is already undistorted.
  bool IsUndistorted() const;

  // Whether the camera model is perspective, i.e. has a focal length and a
  // finite pinhole image plane (so positive-depth cheirality applies).
  // Omnidirectional models such as EQUIRECTANGULAR are not perspective.
  inline bool IsPerspective() const;

  // Whether the camera model is spherical (equirectangular omnidirectional
  // panorama), i.e. the EQUIRECTANGULAR model.
  inline bool IsSpherical() const;

  // Whether the camera model is perspective and fisheye.
  inline bool IsPerspectiveFisheye() const;

  // Whether the camera model is perspective and not fisheye.
  inline bool IsPerspectivePinhole() const;

  // Check whether camera has bogus parameters.
  inline bool HasBogusParams(double min_focal_length_ratio,
                             double max_focal_length_ratio,
                             double max_extra_param) const;

  // Get lower and upper bounds for the parameters consistent with
  // HasBogusParams.
  inline CameraParamBounds ParamsBounds(double min_focal_length_ratio,
                                        double max_focal_length_ratio,
                                        double max_extra_param) const;

  // Project point in image plane to camera ray (not unit normalized).
  inline std::optional<Eigen::Vector2d> CamFromImg(
      const Eigen::Vector2d& image_point) const;

  // Unproject a pixel to a unit 3D bearing vector in the camera frame.
  //
  // Unlike CamFromImg (which returns a 2D normalized coordinate and is
  // therefore limited to the forward hemisphere), this works for any pixel
  // the camera model can unproject — including back-facing rays on
  // omnidirectional cameras.
  inline std::optional<Eigen::Vector3d> CamRayFromImg(
      const Eigen::Vector2d& image_point) const;

  // Convert pixel threshold in image plane to camera frame.
  inline double CamFromImgThreshold(double threshold) const;

  // Project point from camera frame to image plane. Without cheirality check,
  // points behind the camera are projected as well and only points on the
  // camera plane fail.
  inline std::optional<Eigen::Vector2d> ImgFromCam(
      const Eigen::Vector3d& cam_point, bool check_cheirality = true) const;

  // Project point from camera frame to image plane, additionally computing the
  // Jacobian d(x, y) / d(u, v, w). Pass nullptr to skip the Jacobian.
  inline std::optional<Eigen::Vector2d> ImgFromCamWithJac(
      const Eigen::Vector3d& cam_point,
      Eigen::Matrix2x3d* J_uvw,
      bool check_cheirality = true) const;

  // Unproject a pixel to a unit bearing vector together with the Jacobian
  // d(u, v, w) / d(x, y) of that bearing with respect to the pixel.
  //
  // The Jacobian maps image-space perturbations into the tangent plane of the
  // unit sphere at the bearing, which is what allows an epipolar residual to be
  // evaluated in pixel units for any central camera model. Returns std::nullopt
  // if the pixel cannot be unprojected or the projection is rank deficient
  // there.
  inline std::optional<CamRayWithJac> CamRayFromImgWithJac(
      const Eigen::Vector2d& image_point) const;

  // Rescale camera dimensions and accordingly the focal length and
  // and the principal point.
  void Rescale(double scale);
  void Rescale(size_t new_width, size_t new_height);

  inline bool operator==(const Camera& other) const;
  inline bool operator!=(const Camera& other) const;
};

std::ostream& operator<<(std::ostream& stream, const Camera& camera);

////////////////////////////////////////////////////////////////////////////////
// Implementation
////////////////////////////////////////////////////////////////////////////////

const std::string& Camera::ModelName() const {
  return CameraModelIdToName(model_id);
}

sensor_t Camera::SensorId() const {
  return sensor_t(SensorType::CAMERA, camera_id);
}

double Camera::FocalLength() const {
  const span<const size_t> idxs = FocalLengthIdxs();
  THROW_CHECK_EQ(idxs.size(), 1);
  return params[idxs[0]];
}

double Camera::FocalLengthX() const {
  const span<const size_t> idxs = FocalLengthIdxs();
  return params[idxs[0]];
}

double Camera::FocalLengthY() const {
  const span<const size_t> idxs = FocalLengthIdxs();
  return params[idxs[(idxs.size() == 1) ? 0 : 1]];
}

void Camera::SetFocalLength(const double f) {
  const span<const size_t> idxs = FocalLengthIdxs();
  for (const size_t idx : idxs) {
    params[idx] = f;
  }
}

void Camera::SetFocalLengthX(const double fx) {
  const span<const size_t> idxs = FocalLengthIdxs();
  THROW_CHECK_EQ(idxs.size(), 2);
  params[idxs[0]] = fx;
}

void Camera::SetFocalLengthY(const double fy) {
  const span<const size_t> idxs = FocalLengthIdxs();
  THROW_CHECK_EQ(idxs.size(), 2);
  params[idxs[1]] = fy;
}

double Camera::PrincipalPointX() const {
  const span<const size_t> idxs = PrincipalPointIdxs();
  THROW_CHECK_EQ(idxs.size(), 2);
  return params[idxs[0]];
}

double Camera::PrincipalPointY() const {
  const span<const size_t> idxs = PrincipalPointIdxs();
  THROW_CHECK_EQ(idxs.size(), 2);
  return params[idxs[1]];
}

Eigen::Vector2d Camera::PrincipalPoint() const {
  return Eigen::Vector2d(PrincipalPointX(), PrincipalPointY());
}

void Camera::SetPrincipalPointX(const double cx) {
  const span<const size_t> idxs = PrincipalPointIdxs();
  THROW_CHECK_EQ(idxs.size(), 2);
  params[idxs[0]] = cx;
}

void Camera::SetPrincipalPointY(const double cy) {
  const span<const size_t> idxs = PrincipalPointIdxs();
  THROW_CHECK_EQ(idxs.size(), 2);
  params[idxs[1]] = cy;
}

const std::string& Camera::ParamsInfo() const {
  return CameraModelParamsInfo(model_id);
}

span<const size_t> Camera::FocalLengthIdxs() const {
  return CameraModelFocalLengthIdxs(model_id);
}

span<const size_t> Camera::PrincipalPointIdxs() const {
  return CameraModelPrincipalPointIdxs(model_id);
}

span<const size_t> Camera::MetaDataParamsIdxs() const {
  return CameraModelMetaDataParamsIdxs(model_id);
}

span<const size_t> Camera::ExtraParamsIdxs() const {
  return CameraModelExtraParamsIdxs(model_id);
}

bool Camera::IsPerspective() const {
  return CameraModelIsPerspective(model_id);
}

bool Camera::IsSpherical() const { return CameraModelIsSpherical(model_id); }

bool Camera::IsPerspectiveFisheye() const {
  return CameraModelIsPerspectiveFisheye(model_id);
}

bool Camera::IsPerspectivePinhole() const {
  return CameraModelIsPerspectivePinhole(model_id);
}

bool Camera::VerifyParams() const {
  return CameraModelVerifyParams(model_id, params);
}

bool Camera::HasBogusParams(const double min_focal_length_ratio,
                            const double max_focal_length_ratio,
                            const double max_extra_param) const {
  return CameraModelHasBogusParams(model_id,
                                   params,
                                   width,
                                   height,
                                   min_focal_length_ratio,
                                   max_focal_length_ratio,
                                   max_extra_param);
}

CameraParamBounds Camera::ParamsBounds(const double min_focal_length_ratio,
                                       const double max_focal_length_ratio,
                                       const double max_extra_param) const {
  return CameraModelParamsBounds(model_id,
                                 width,
                                 height,
                                 min_focal_length_ratio,
                                 max_focal_length_ratio,
                                 max_extra_param);
}

std::optional<Eigen::Vector2d> Camera::CamFromImg(
    const Eigen::Vector2d& image_point) const {
  return CameraModelCamFromImg(model_id, params, image_point);
}

std::optional<Eigen::Vector3d> Camera::CamRayFromImg(
    const Eigen::Vector2d& image_point) const {
  return CameraModelCamRayFromImg(model_id, params, image_point);
}

double Camera::CamFromImgThreshold(const double threshold) const {
  return CameraModelCamFromImgThreshold(model_id, params, threshold);
}

std::optional<Eigen::Vector2d> Camera::ImgFromCam(
    const Eigen::Vector3d& cam_point, const bool check_cheirality) const {
  return CameraModelImgFromCam(model_id, params, cam_point, check_cheirality);
}

std::optional<Eigen::Vector2d> Camera::ImgFromCamWithJac(
    const Eigen::Vector3d& cam_point,
    Eigen::Matrix2x3d* J_uvw,
    const bool check_cheirality) const {
  return CameraModelImgFromCamWithJac(
      model_id, params, cam_point, J_uvw, check_cheirality);
}

std::optional<CamRayWithJac> Camera::CamRayFromImgWithJac(
    const Eigen::Vector2d& image_point) const {
  const std::optional<Eigen::Vector3d> cam_ray = CamRayFromImg(image_point);
  if (!cam_ray.has_value()) {
    return std::nullopt;
  }
  Eigen::Matrix2x3d J_uvw;
  if (!ImgFromCamWithJac(*cam_ray, &J_uvw).has_value()) {
    return std::nullopt;
  }
  const std::optional<Eigen::Matrix3x2d> J_ray =
      CamRayFromImgJac(*cam_ray, J_uvw);
  if (!J_ray.has_value()) {
    return std::nullopt;
  }
  return CamRayWithJac{*cam_ray, *J_ray};
}

bool Camera::operator==(const Camera& other) const {
  return camera_id == other.camera_id && model_id == other.model_id &&
         width == other.width && height == other.height &&
         params == other.params && source == other.source;
}

bool Camera::operator!=(const Camera& other) const { return !(*this == other); }

}  // namespace colmap
