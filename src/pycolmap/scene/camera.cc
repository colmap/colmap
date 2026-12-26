// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/scene/camera.h"

#include "colmap/scene/point2d.h"
#include "colmap/sensor/models.h"
#include "colmap/util/logging.h"
#include "colmap/util/misc.h"
#include "colmap/util/types.h"

#include "pycolmap/helpers.h"
#include "pycolmap/pybind11_extension.h"
#include "pycolmap/scene/types.h"

#include <memory>
#include <sstream>

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>

using namespace colmap;
using namespace pybind11::literals;
namespace py = pybind11;

void BindCamera(py::module& m) {
  py::enum_<CameraModelId> PyCameraModelId(m, "CameraModelId");
  PyCameraModelId.value("INVALID", CameraModelId::kInvalid);
#define CAMERA_MODEL_CASE(CameraModel) \
  PyCameraModelId.value(CameraModel::model_name.c_str(), CameraModel::model_id);

  CAMERA_MODEL_CASES

#undef CAMERA_MODEL_CASE
  AddStringToEnumConstructor(PyCameraModelId);
  py::implicitly_convertible<int, CameraModelId>();

  py::enum_<CameraSource> PyCameraSource(m, "CameraSource");
  PyCameraSource.value("BEST", CameraSource::BEST)
      .value("UNKNOWN", CameraSource::UNKNOWN)
      .value("USER", CameraSource::USER)
      .value("GUESS", CameraSource::GUESS)
      .value("EXIF", CameraSource::EXIF)
      .value("SINGLE_VIEW", CameraSource::SINGLE_VIEW)
      .value("VIEW_GRAPH", CameraSource::VIEW_GRAPH);
  AddStringToEnumConstructor(PyCameraSource);
  py::implicitly_convertible<int, CameraSource>();

  py::classh<Camera> PyCamera(m, "Camera");
  PyCamera.def(py::init<>())
      .def_static("create_from_model_id",
                  &Camera::CreateFromModelId,
                  "camera_id"_a,
                  "model"_a,
                  "focal_length"_a,
                  "width"_a,
                  "height"_a,
                  "source"_a = CameraSource::UNKNOWN)
      .def_static("create_from_model_name",
                  &Camera::CreateFromModelName,
                  "camera_id"_a,
                  "model_name"_a,
                  "focal_length"_a,
                  "width"_a,
                  "height"_a,
                  "source"_a = CameraSource::UNKNOWN,
                  "Create camera from model name string.")
      .def_readwrite(
          "camera_id", &Camera::camera_id, "Unique identifier of the camera.")
      .def_property_readonly(
          "sensor_id", &Camera::SensorId, "Unique identifier of the sensor.")
      .def_readwrite("model", &Camera::model_id, "Camera model.")
      .def_property_readonly(
          "model_name", &Camera::ModelName, "Camera model name as string.")
      .def_readwrite("width", &Camera::width, "Width of camera sensor.")
      .def_readwrite("height", &Camera::height, "Height of camera sensor.")
      .def("mean_focal_length", &Camera::MeanFocalLength)
      .def_property(
          "focal_length", &Camera::FocalLength, &Camera::SetFocalLength)
      .def_property(
          "focal_length_x", &Camera::FocalLengthX, &Camera::SetFocalLengthX)
      .def_property(
          "focal_length_y", &Camera::FocalLengthY, &Camera::SetFocalLengthY)
      .def_property(
          "has_prior_focal_length",
          &Camera::HasPriorFocalLength,
          [](Camera& camera, bool has_prior) {
            PyErr_WarnEx(
                PyExc_DeprecationWarning,
                "Camera.has_prior_focal_length setter is deprecated, set "
                "Camera.source directly instead.",
                1);
            camera.source =
                has_prior ? CameraSource::USER : CameraSource::GUESS;
          })
      .def_property(
          "source",
          [](const Camera& camera) { return camera.source; },
          [](Camera& camera, CameraSource source) {
            if (source == CameraSource::BEST) {
              throw py::value_error(
                  "Camera.source cannot be BEST. BEST is a database query "
                  "selector, not a valid camera source.");
            }
            camera.source = source;
          },
          "Origin/source of the camera calibration.")
      .def_property("principal_point_x",
                    &Camera::PrincipalPointX,
                    &Camera::SetPrincipalPointX)
      .def_property("principal_point_y",
                    &Camera::PrincipalPointY,
                    &Camera::SetPrincipalPointY)
      .def("focal_length_idxs",
           &Camera::FocalLengthIdxs,
           "Indices of focal length parameters in params property.")
      .def("principal_point_idxs",
           &Camera::PrincipalPointIdxs,
           "Indices of principal point parameters in params property.")
      .def("extra_params_idxs",
           &Camera::ExtraParamsIdxs,
           "Indices of extra parameters in params property.")
      .def("metadata_params_idxs",
           &Camera::MetaDataParamsIdxs,
           "Indices of metadata parameters in params property (only "
           "spherical models have these; empty for perspective models).")
      .def("calibration_matrix",
           &Camera::CalibrationMatrix,
           "Compute calibration matrix from params.")
      .def_property_readonly(
          "params_info",
          &Camera::ParamsInfo,
          "Get human-readable information about the parameter vector "
          "ordering.")
      .def_property(
          "params",
          [](Camera& self) {
            // Return a view (via a numpy array) instead of a copy.
            return Eigen::Map<Eigen::VectorXd>(self.params.data(),
                                               self.params.size());
          },
          [](Camera& self, const std::vector<double>& params) {
            self.params = params;
          },
          "Camera parameters.")
      .def("params_to_string",
           &Camera::ParamsToString,
           "Concatenate parameters as comma-separated list.")
      .def("set_params_from_string",
           &Camera::SetParamsFromString,
           "params"_a,
           "Set camera parameters from comma-separated list.")
      .def("verify_params",
           &Camera::VerifyParams,
           "Check whether parameters are valid, i.e. the parameter vector has"
           " the correct dimensions that match the specified camera model and"
           " contains only finite values.")
      .def("has_bogus_params",
           &Camera::HasBogusParams,
           "min_focal_length_ratio"_a,
           "max_focal_length_ratio"_a,
           "max_extra_param"_a,
           "Check whether camera has bogus parameters.")
      .def(
          "params_bounds",
          [](const Camera& self,
             const double min_focal_length_ratio,
             const double max_focal_length_ratio,
             const double max_extra_param) {
            CameraParamBounds bounds = self.ParamsBounds(min_focal_length_ratio,
                                                         max_focal_length_ratio,
                                                         max_extra_param);
            return std::make_pair(std::move(bounds.lower),
                                  std::move(bounds.upper));
          },
          "min_focal_length_ratio"_a,
          "max_focal_length_ratio"_a,
          "max_extra_param"_a,
          "Get (lower, upper) bounds for camera parameters consistent with "
          "has_bogus_params.")
      .def("is_undistorted",
           &Camera::IsUndistorted,
           "Check whether camera is already undistorted.")
      .def("is_perspective",
           &Camera::IsPerspective,
           "Whether the camera model is perspective, i.e. has a focal length "
           "and a finite pinhole image plane (so positive-depth cheirality "
           "applies). Omnidirectional models such as EQUIRECTANGULAR are not "
           "perspective.")
      .def("is_spherical",
           &Camera::IsSpherical,
           "Whether the camera model is spherical (equirectangular "
           "omnidirectional panorama).")
      .def("is_perspective_fisheye",
           &Camera::IsPerspectiveFisheye,
           "Whether the camera model is perspective and fisheye.")
      .def("is_perspective_pinhole",
           &Camera::IsPerspectivePinhole,
           "Whether the camera model is perspective and not fisheye.")
      .def("cam_from_img",
           &Camera::CamFromImg,
           "image_point"_a,
           "Unproject point in image plane to camera frame.")
      .def(
          "cam_from_img",
          [](const Camera& self,
             const py::EigenDRef<const Eigen::MatrixX2d>& image_points) {
            std::vector<Eigen::Vector2d> cam_points(image_points.rows());
            for (Eigen::Index i = 0; i < image_points.rows(); ++i) {
              const std::optional<Eigen::Vector2d> cam_point =
                  self.CamFromImg(image_points.row(i));
              if (cam_point) {
                cam_points[i] = *cam_point;
              } else {
                cam_points[i].setConstant(
                    std::numeric_limits<double>::quiet_NaN());
              }
            }
            return cam_points;
          },
          "image_points"_a,
          "Unproject list of points in image plane to camera frame.")
      .def(
          "cam_from_img",
          [](const Camera& self, const Point2DVector& image_points) {
            std::vector<Eigen::Vector2d> cam_points(image_points.size());
            for (size_t i = 0; i < image_points.size(); ++i) {
              const std::optional<Eigen::Vector2d> cam_point =
                  self.CamFromImg(image_points[i].xy);
              if (cam_point) {
                cam_points[i] = *cam_point;
              } else {
                cam_points[i].setConstant(
                    std::numeric_limits<double>::quiet_NaN());
              }
            }
            return cam_points;
          },
          "image_points"_a,
          "Unproject list of points in image plane to camera frame.")
      .def("cam_ray_from_img",
           &Camera::CamRayFromImg,
           "image_point"_a,
           "Unproject point in image plane to a unit bearing vector in the "
           "camera frame. Unlike cam_from_img, this supports back-facing rays "
           "of omnidirectional cameras.")
      .def(
          "cam_ray_from_img",
          [](const Camera& self,
             const py::EigenDRef<const Eigen::MatrixX2d>& image_points) {
            std::vector<Eigen::Vector3d> cam_rays(image_points.rows());
            for (Eigen::Index i = 0; i < image_points.rows(); ++i) {
              const std::optional<Eigen::Vector3d> cam_ray =
                  self.CamRayFromImg(image_points.row(i));
              if (cam_ray) {
                cam_rays[i] = *cam_ray;
              } else {
                cam_rays[i].setConstant(
                    std::numeric_limits<double>::quiet_NaN());
              }
            }
            return cam_rays;
          },
          "image_points"_a,
          "Unproject list of points in image plane to unit bearing vectors in "
          "the camera frame.")
      .def(
          "cam_ray_from_img",
          [](const Camera& self, const Point2DVector& image_points) {
            std::vector<Eigen::Vector3d> cam_rays(image_points.size());
            for (size_t i = 0; i < image_points.size(); ++i) {
              const std::optional<Eigen::Vector3d> cam_ray =
                  self.CamRayFromImg(image_points[i].xy);
              if (cam_ray) {
                cam_rays[i] = *cam_ray;
              } else {
                cam_rays[i].setConstant(
                    std::numeric_limits<double>::quiet_NaN());
              }
            }
            return cam_rays;
          },
          "image_points"_a,
          "Unproject list of points in image plane to unit bearing vectors in "
          "the camera frame.")
      .def("cam_from_img_threshold",
           &Camera::CamFromImgThreshold,
           "threshold"_a,
           "Convert pixel threshold in image plane to world space.")
      .def("img_from_cam",
           &Camera::ImgFromCam,
           "cam_point"_a,
           "check_cheirality"_a = true,
           "Project point from camera frame to image plane. Without cheirality "
           "check, points behind the camera are projected as well.")
      .def(
          "img_from_cam",
          [](const Camera& self,
             const py::EigenDRef<const Eigen::MatrixX3d>& cam_points,
             const bool check_cheirality) {
            const size_t num_points = cam_points.rows();
            std::vector<Eigen::Vector2d> image_points(num_points);
            for (size_t i = 0; i < num_points; ++i) {
              const std::optional<Eigen::Vector2d> image_point =
                  self.ImgFromCam(cam_points.row(i), check_cheirality);
              if (image_point) {
                image_points[i] = *image_point;
              } else {
                image_points[i].setConstant(
                    std::numeric_limits<double>::quiet_NaN());
              }
            }
            return image_points;
          },
          "cam_points"_a,
          "check_cheirality"_a = true,
          "Project list of points from camera frame to image plane. Without "
          "cheirality check, points behind the camera are projected as well.")
      .def("rescale",
           py::overload_cast<size_t, size_t>(&Camera::Rescale),
           "new_width"_a,
           "new_height"_a,
           "Rescale the camera dimensions and accordingly the "
           "focal length and the principal point.")
      .def("rescale",
           py::overload_cast<double>(&Camera::Rescale),
           "scale"_a,
           "Rescale the camera dimensions and accordingly the "
           "focal length and the principal point.");
  MakeDataclass(PyCamera,
                {"camera_id", "model", "width", "height", "params", "source"});

  py::bind_map<CameraMap>(m, "CameraMap");
}
