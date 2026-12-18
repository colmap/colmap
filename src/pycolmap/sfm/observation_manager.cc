// SPDX-License-Identifier: BSD-3-Clause

#include "colmap/sfm/observation_manager.h"

#include "pycolmap/helpers.h"
#include "pycolmap/pybind11_extension.h"

#include <memory>
#include <optional>

#include <pybind11/eigen.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

using namespace colmap;
using namespace pybind11::literals;
namespace py = pybind11;

void BindObservationManager(py::module& m) {
  using ImagePairStat = ObservationManager::ImagePairStat;
  py::classh_ext<ImagePairStat>(m, "ImagePairStat")
      .def(py::init<>())
      .def_readwrite("num_tri_corrs", &ImagePairStat::num_tri_corrs)
      .def_readwrite("num_total_corrs", &ImagePairStat::num_total_corrs);

  auto PyReprojectionErrorType =
      py::enum_<ReprojectionErrorType>(m, "ReprojectionErrorType")
          .value("PIXEL", ReprojectionErrorType::PIXEL)
          .value("NORMALIZED", ReprojectionErrorType::NORMALIZED)
          .value("ANGULAR", ReprojectionErrorType::ANGULAR);
  AddStringToEnumConstructor(PyReprojectionErrorType);

  py::classh<ObservationManager>(m, "ObservationManager")
      .def(py::init(
               [](Reconstruction& reconstruction,
                  std::shared_ptr<const CorrespondenceGraph>
                      correspondence_graph,
                  std::optional<FlatHashMap<image_t, double>> keypoint_scales) {
                 return std::make_shared<ObservationManager>(
                     reconstruction,
                     std::move(correspondence_graph),
                     keypoint_scales.has_value()
                         ? std::move(*keypoint_scales)
                         : FlatHashMap<image_t, double>{});
               }),
           "reconstruction"_a,
           "correspondence_graph"_a = py::none(),
           "keypoint_scales"_a = py::none(),
           py::keep_alive<1, 2>())
      .def_property_readonly("image_pairs", &ObservationManager::ImagePairs)
      .def_property_readonly("keypoint_scales",
                             &ObservationManager::KeypointScales)
      .def("keypoint_scale", &ObservationManager::KeypointScale, "image_id"_a)
      .def("add_image",
           &ObservationManager::AddImage,
           "image_id"_a,
           "Incrementally add an image for streaming/online SfM.")
      .def("add_point3D",
           &ObservationManager::AddPoint3D,
           "xyz"_a,
           "track"_a,
           "color"_a = Eigen::Vector3ub::Zero(),
           "Add new 3D object, and return its unique ID.")
      .def("add_observation",
           &ObservationManager::AddObservation,
           "point3D_id"_a,
           "track_element"_a,
           "Add observation to existing 3D point.")
      .def("delete_point3D",
           &ObservationManager::DeletePoint3D,
           "point3D_id"_a,
           "Delete a 3D point, and all its references in the observed images.")
      .def("delete_observation",
           &ObservationManager::DeleteObservation,
           "image_id"_a,
           "point2D_idx"_a,
           "Delete one observation from an image and the corresponding 3D "
           "point. Note that this deletes the entire 3D point, if the track has"
           " two elements prior to calling this method.")
      .def(
          "merge_points3D",
          &ObservationManager::MergePoints3D,
          "point3D_id1"_a,
          "point3D_id2"_a,
          "Merge two 3D points and return new identifier of new 3D point."
          "The location of the merged 3D point is a weighted average of the "
          "two original 3D point's locations according to their track lengths.")
      .def("filter_points3D",
           &ObservationManager::FilterPoints3D,
           "max_reproj_error"_a,
           "min_tri_angle"_a,
           "point3D_ids"_a,
           "Filter 3D points with large reprojection error, negative depth, or"
           "insufficient triangulation angle. Return the number of filtered "
           "observations.")
      .def("filter_points3D_in_images",
           &ObservationManager::FilterPoints3DInImages,
           "max_reproj_error"_a,
           "min_tri_angle"_a,
           "image_ids"_a,
           "Filter 3D points with large reprojection error, negative depth, or"
           "insufficient triangulation angle. Return the number of filtered "
           "observations.")
      .def("filter_all_points3D",
           &ObservationManager::FilterAllPoints3D,
           "max_reproj_error"_a,
           "min_tri_angle"_a,
           "Filter 3D points with large reprojection error, negative depth, or"
           "insufficient triangulation angle. Return the number of filtered "
           "observations.")
      .def("filter_points3D_with_short_tracks",
           &ObservationManager::FilterPoints3DWithShortTracks,
           "min_track_length"_a,
           "Filter points with track length below threshold. Return the number "
           "of filtered observations.")
      .def("filter_observations_with_negative_depth",
           &ObservationManager::FilterObservationsWithNegativeDepth,
           "Filter observations that have negative depth. Return the number of "
           "filtered observations.")
      .def("find_points3D_with_small_triangulation_angle",
           &ObservationManager::FindPoints3DWithSmallTriangulationAngle,
           "min_tri_angle"_a,
           "point3D_ids"_a,
           "Find points with insufficient triangulation angle in degrees over "
           "the explicit point-ID domain without modifying the reconstruction.")
      .def("filter_points3D_with_large_reprojection_error",
           &ObservationManager::FilterPoints3DWithLargeReprojectionError,
           "max_error"_a,
           "point3D_ids"_a,
           "error_type"_a = ReprojectionErrorType::PIXEL,
           "Filter observations with large reprojection error. For PIXEL, "
           "max_error is multiplied by per-image keypoint_scales if provided "
           "(defaulting to 1.0 if absent); for NORMALIZED, it is the "
           "normalized reprojection error; for ANGULAR, it is the angular "
           "error in degrees. Return the number of filtered observations.")
      .def("filter_points3D_with_small_triangulation_angle",
           &ObservationManager::FilterPoints3DWithSmallTriangulationAngle,
           "min_tri_angle"_a,
           "point3D_ids"_a,
           "Filter 3D points with insufficient triangulation angle in degrees. "
           "Return the number of filtered observations.")
      .def("filter_frames",
           &ObservationManager::FindFramesToFilter,
           "min_focal_length_ratio"_a,
           "max_focal_length_ratio"_a,
           "max_extra_param"_a,
           "min_num_observations"_a,
           "Find frames that should be filtered due to having no observations "
           "or bogus camera parameters, without de-registering them. Pass them "
           "to DeRegisterFrame to reset their pose."
           "Return the identifiers of the frames to filter.")
      .def("register_frame",
           &ObservationManager::RegisterFrame,
           "frame_id"_a,
           "Register an existing frame, and all its references..")
      .def("deregister_frame",
           &ObservationManager::DeRegisterFrame,
           "frame_id"_a,
           "De-register an existing frame, and all its references.")
      .def("num_observations",
           &ObservationManager::NumObservations,
           "image_id"_a,
           "Number of observations, i.e. the number of image points that"
           "have at least one correspondence to another image.")
      .def("num_correspondences",
           &ObservationManager::NumCorrespondences,
           "image_id"_a,
           "Number of correspondences for all image points.")
      .def("num_visible_correspondences",
           &ObservationManager::NumVisibleCorrespondences,
           "image_id"_a,
           "Number of visible correspondences for all image points.")
      .def("num_visible_points3D",
           &ObservationManager::NumVisiblePoints3D,
           "image_id"_a,
           "Get the number of observations that see a triangulated point, i.e. "
           "the number of image points that have at least one correspondence to"
           "a triangulated point in another image.")
      .def("point3D_visibility_score",
           &ObservationManager::Point3DVisibilityScore,
           "image_id"_a,
           "Get the score of triangulated observations. In contrast to"
           "`NumVisiblePoints3D`, this score also captures the distribution"
           "of triangulated observations in the image. This is useful to "
           "select the next best image in incremental reconstruction, because a"
           "more uniform distribution of observations results in more robust "
           "registration.")
      .def("increment_correspondence_has_point3D",
           &ObservationManager::IncrementCorrespondenceHasPoint3D,
           "image_id"_a,
           "point2D_idx"_a,
           "Indicate that another image has a point that is triangulated and "
           "has a correspondence to this image point.")
      .def("decrement_correspondence_has_point3D",
           &ObservationManager::DecrementCorrespondenceHasPoint3D,
           "image_id"_a,
           "point2D_idx"_a,
           "Indicate that another image has a point that is not triangulated "
           "any more and has a correspondence to this image point. This assumes"
           "that `IncrementCorrespondenceHasPoint3D` was called for the same"
           "image point and correspondence before.")
      .def("__repr__", &CreateRepresentation<ObservationManager>);
}
